#!/usr/bin/env python3
"""CODE-SHARP skill discovery and training loop.

Each iteration:
  1. a proposal worker asks the LLM for novel skills (and, after
     `min_iterations_for_evolution`, mutations of existing skills),
  2. the goal-conditioned agent is trained on the current skill archive,
  3. novel skills are evaluated and accepted/rejected, and mutations are
     compared against their parent skill (the best one becomes the elite),
  4. the archive and model checkpoints are saved to experiments/<run_name>.

Usage:
    python train.py --config config/classic.yaml --user_config config/user.yaml
or  scripts/train_classic.sh config/user.yaml
"""
import os
import sys
import argparse
import json
import gc
import multiprocessing
import queue as queue_lib
from typing import Dict

from codesharp.config import load_config, USER_KEYS

# CUDA_VISIBLE_DEVICES must be set before JAX is imported.
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--config", type=str, required=False)
parser.add_argument("--user_config", type=str, required=False)
_args, _ = parser.parse_known_args()
if _args.config:
    try:
        _config_data = load_config(_args.config, _args.user_config)
        _cuda_devices = _config_data.get("env_cuda_visible_devices", "0")
        print(f"[Main] Early Setup: Setting CUDA_VISIBLE_DEVICES={_cuda_devices}")
        os.environ["CUDA_VISIBLE_DEVICES"] = str(_cuda_devices)
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    except Exception as e:
        print(f"[Main] Warning: Could not load config early: {e}")

import flax.serialization
import wandb
import jax

from codesharp.trainer import Trainer, save_checkpoint, save_checkpoint_latest
from codesharp.workers import skill_proposal_worker, mutation_evaluation_worker, batch_evaluation_worker, training_worker
from codesharp.archive import Archive
from codesharp.print_utils import print_skill_performance
from codesharp.envs import get_env_bundle


def cleanup_resources():
    """
    Cleans up resources to free VRAM and system memory.
    """
    print("[Main] Cleaning up resources...")
    
    # 1. Clear JAX compilation cache
    jax.clear_caches()
    
    # 2. Garbage Collection
    gc.collect()
    
    # 3. Terminate lingering processes
    # We only want to kill workers that are no longer needed.
    # Any active children at this point are likely zombies or previous workers that didn't exit.
    active = multiprocessing.active_children()
    if active:
        print(f"[Main] Terminating {len(active)} lingering processes...")
        for p in active:
            p.terminate()
            p.join()
    
    print("[Main] Cleanup complete.")

def collect_results(result_queue, processes, num_results):
    """Collects `num_results` results from worker processes. A worker that dies
    without reporting (e.g. killed for running out of memory) yields an error
    result instead of blocking the main loop forever."""
    results = []
    while len(results) < num_results:
        try:
            results.append(result_queue.get(timeout=30))
        except queue_lib.Empty:
            if any(p.is_alive() for p in processes):
                continue
            try:  # a result may have arrived just before the last worker exited
                while len(results) < num_results:
                    results.append(result_queue.get(timeout=1))
            except queue_lib.Empty:
                exit_codes = [p.exitcode for p in processes]
                error = {"status": "error", "error": f"worker exited without a result (exit codes {exit_codes})"}
                results += [error] * (num_results - len(results))
    return results

def main_parallel(config: Dict):
    """
    Parallel version of the main loop.
    """

    # Set start method to spawn to avoid JAX/CUDA issues
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    # --- 1. Setup Run Directory and Environment ---
    run_name = config["run_name"]
    print(f"Starting run '{run_name}'. Archives and checkpoints are saved in experiments/{run_name}.")
    
    # Initialize WandB (Main Process)
    wandb.init(
        project=config.get("wandb_project", "code-sharp"),
        entity=config.get("wandb_entity"),
        mode=config.get("wandb_mode"),
        config=config,
        name=run_name,
        sync_tensorboard=False,
        monitor_gym=False,
        save_code=True,
    )

    # Define table for discovered skills
    skills_table = wandb.Table(columns=["Iteration", "Skill Name", "Type", "Description", "Code", "Score", "Parent"], log_mode="MUTABLE")

    # --- 2. Build env bundle (determines env type, sets CRAFTAX_VARIANT) ---
    env_bundle = get_env_bundle(config)

    # --- 3. Initialize Archive ---
    skill_archive = Archive()
    load_dir = config.get("load_from_dir") or os.path.join("experiments", run_name)
    skill_archive.initialise()
    skill_archive.pytest_test_file = env_bundle["pytest_test_file"]
    start_iteration = 0
    if config.get("restart_from_checkpoint"):
        print(f"--- Loading archive from: {load_dir} ---")
        base_history_path = os.path.join(load_dir, "base_skill_repertoire_history.json")
        elite_history_path = os.path.join(load_dir, "elite_skill_repertoire_history.json")
        start_iteration = skill_archive.load_archive(base_history_path, elite_history_path)
        failed_proposals_path = os.path.join(load_dir, "failed_novel_skill_proposals_history.json")
        failed_mutations_path = os.path.join(load_dir, "failed_mutation_proposals_history.json")
        skill_archive.load_failed_histories(failed_proposals_path, failed_mutations_path)

    # --- 4. Initialize Trainer (Main) ---
    trainer = Trainer(config, skill_archive, env_bundle=env_bundle)
    train_state = trainer.initialise()
    
    # Serialize initial state to bytes and keep it on CPU
    train_state_bytes = flax.serialization.to_bytes(train_state)

    # --- 5. Main Parallel Loop ---
    for i in range(start_iteration, config["num_iterations"]):
        print(f"\n--- Iteration {i}/{config['num_iterations']} (Parallel Proposals) ---")
        
        # Prepare Queues
        result_queue = multiprocessing.Queue()
        
        # Prepare Data
        archive_state = skill_archive.get_state()
        
        # Collect Mutation Parents
        mutation_parents = []
        do_mutation = (i >= config["min_iterations_for_evolution"] and skill_archive.num_skills > 0)
        
        if do_mutation:
            num_mutation_workers = config["num_mutation_workers"]
            print(f"Sampling {num_mutation_workers} parent skills for evolution...")
            
            for m_idx in range(num_mutation_workers):
                sampled_parent_skill = skill_archive.sample_parent_skill(config["success_rate_cutoff"])
                
                if sampled_parent_skill in list(skill_archive.elite_skill_repertoire.keys()):
                    sampled_parent_code = skill_archive.elite_skill_code_repertoire[sampled_parent_skill]
                    sampled_parent_dict = skill_archive.elite_skill_repertoire[sampled_parent_skill]
                else:
                    sampled_parent_code = skill_archive.base_skill_code_repertoire[sampled_parent_skill] 
                    sampled_parent_dict = skill_archive.base_skill_repertoire[sampled_parent_skill]
                
                mutation_parents.append({
                    "name": sampled_parent_skill,
                    "code": sampled_parent_code,
                    "dict": sampled_parent_dict
                })
        
        p_worker = multiprocessing.Process(
            target=skill_proposal_worker,
            args=(config, archive_state, i, mutation_parents, result_queue)
        )
        
        print("Starting unified proposal worker...")
        p_worker.start()
            
        # --- 3. Run Main Agent Training (While workers are proposing) ---
        if archive_state["num_skills"] > 0:
            print("[Main] Running Agent Training (in subprocess)...")
            
            # Prepare queue
            train_queue = multiprocessing.Queue()

            # Spawn Training Worker
            t_worker = multiprocessing.Process(
                target=training_worker,
                args=(config, archive_state, train_state_bytes, trainer.persistent_global_counters,
                      trainer.skill_iteration, trainer.global_episode_counter, train_queue)
            )
            t_worker.start()
            
            # Wait for result
            train_result = collect_results(train_queue, [t_worker], 1)[0]
            t_worker.join()
            
            if train_result["status"] == "success":
                train_state_bytes = train_result["state_bytes"]
                # Update local object for structure/checkpointing
                train_state = flax.serialization.from_bytes(train_state, train_state_bytes)
                trainer.persistent_global_counters = train_result["global_counters"]
                trainer.global_episode_counter = train_result["global_episode"]
                skill_success_rates = train_result["skill_success_rates"]
                final_episode_stats = skill_success_rates[-1]

                for stat in final_episode_stats:
                    skill_name = stat["skill_name"]
                    success_rate = stat.get("sampled_success_rate") or 0.0
                    skill_archive.skill_performance[skill_name] = success_rate
                print_skill_performance(skill_archive.skill_performance)
                print("[Main] Training finished successfully. Updated train_state received.")
            else:
                print(f"[Main] Training failed: {train_result.get('error')}")
        
        # --- 4. Collect & Evaluate Proposals ---
        print("[Main] Waiting for proposal worker...")
        
        worker_result = collect_results(result_queue, [p_worker], 1)[0]
        p_worker.join()
        cleanup_resources()
        
        print("[Main] Worker finished. Starting Evaluation...")
        
        if worker_result["status"] == "error" and "Max retries exceeded" in worker_result.get("error", ""):
            print(f"[Main] Critical Error: {worker_result.get('error')}")
            print("[Main] Terminating script as requested.")
            sys.exit(1)
        
        if worker_result["status"] == "success":
            results = worker_result["results"]
            
            # A. Evaluate Novel Skills
            novel_codes = results["novel"].get("code", {})
            novel_dicts = results["novel"].get("dict", {})
            
            if novel_codes:
                print(f"[Main] Evaluating Novel Skills: {list(novel_codes.keys())}")
                
                # Offload to worker
                eval_queue = multiprocessing.Queue()
                
                eval_worker = multiprocessing.Process(
                    target=batch_evaluation_worker,
                    args=(config, archive_state, train_state_bytes, novel_codes, novel_dicts, trainer.persistent_global_counters,
                          trainer.skill_iteration, trainer.global_episode_counter, eval_queue)
                )
                eval_worker.start()
                
                eval_result = collect_results(eval_queue, [eval_worker], 1)[0]
                eval_worker.join()
                
                cleanup_resources()
                
                if eval_result["status"] == "success":
                    results_map = eval_result["results"]
                    # The evaluation state is discarded: only the archive changes.
                    for name, res in results_map.items():
                        skill_accepted = res["accepted"]
                        score = res["score"]
                        
                        if skill_accepted:
                            print(f"[Main] Skill {name} accepted (Score: {score})")
                            skill_archive.add_new_proposals({name: novel_codes[name]}, {name: novel_dicts[name]}, [name], {name: score})
                            
                            skills_table.add_data(
                                i, name, novel_dicts[name].get("Skill Type", "N/A"), 
                                novel_dicts[name].get("Skill Description", "N/A"), novel_codes[name], score, "None"
                            )

                        else:
                            print(f"[Main] Skill {name} rejected (Score: {score})")
                            skill_archive.failed_proposals.append(novel_dicts[name])
                
                else:
                    print("[Main] Evaluation failed {}".format(eval_result.get("error")))

            else:
                print("[Main] No novel skills to evaluate.")

            # B. Evaluate Mutation Skills
            mutation_codes = results["mutation"].get("code", {})
            mutation_dicts = results["mutation"].get("dict", {})

            if mutation_codes:
                print(f"[Main] Evaluating {len(mutation_codes)} mutations in parallel...")
                
                # We need to group by parent to compare against base
                # But we can just run all evaluations and then group
                
                # Prepare evaluation tasks
                eval_tasks = []
                
                # 1. Mutations
                for name, code in mutation_codes.items():
                    parent_name = mutation_dicts[name].get("Parent Skill", "Unknown")
                    mutation_name = mutation_dicts[name].get("Mutation Name", "Unknown")
                    eval_tasks.append({
                        "name": mutation_name,
                        "code": code,
                        "dict": mutation_dicts[name],
                        "parent": parent_name,
                        "is_base": False
                    })
                    
                # 2. Base Skills (Parents)
                # We need to evaluate the base skill for each parent involved
                parent_names = set(t["parent"] for t in eval_tasks)
                for p_name in parent_names:
                    # Get base skill dict/code from archive
                    if p_name in skill_archive.elite_skill_repertoire:
                        p_dict = skill_archive.elite_skill_repertoire[p_name]
                        p_code = skill_archive.elite_skill_code_repertoire[p_name]
                    else:
                        p_dict = skill_archive.base_skill_repertoire.get(p_name)
                        p_code = skill_archive.base_skill_code_repertoire.get(p_name)
                    
                    if p_dict:
                        eval_tasks.append({
                            "name": p_name,
                            "code": p_code,
                            "dict": p_dict,
                            "parent": p_name, # Parent of base is itself for grouping
                            "is_base": True
                        })
                
                # Each evaluation worker runs its own 512 environments
                total_evals = len(eval_tasks)
                worker_num_envs = 512
                print(f"[Main] Spawning {total_evals} workers with {worker_num_envs} envs each.")
                
                
                # Create a modified config for workers
                worker_config = config.copy()
                worker_config["num_envs"] = worker_num_envs
                
                # Spawn Workers
                eval_queue = multiprocessing.Queue()
                eval_processes = []
                                
                for task in eval_tasks:
                    p = multiprocessing.Process(
                        target=mutation_evaluation_worker,
                        args=(worker_config, archive_state, train_state_bytes, task, trainer.persistent_global_counters, eval_queue)
                    )
                    p.start()
                    eval_processes.append(p)
                
                # Collect Results
                eval_results = collect_results(eval_queue, eval_processes, len(eval_tasks))
                
                for p in eval_processes:
                    p.join()
                
                # Cleanup after workers finish
                cleanup_resources()
                
                # Process Results
                # Group by parent
                results_by_parent = {}
                for res in eval_results:
                    if res["status"] == "success":
                        parent = res["parent"]
                        if parent not in results_by_parent:
                            results_by_parent[parent] = {"base": None, "mutations": []}
                        
                        if res["is_base"]:
                            results_by_parent[parent]["base"] = res
                        else:
                            results_by_parent[parent]["mutations"].append(res)
                    else:
                        print(f"[Main] Evaluation failed for {res.get('name')}: {res.get('error')}")

                # Select Best
                for parent, data in results_by_parent.items():
                    base_res = data["base"]
                    mutations = data["mutations"]
                    
                    if not base_res:
                        print(f"[Main] Warning: No base result for {parent}")
                        base_score = -1.0
                    else:
                        base_score = base_res["score"]
                        
                    best_mutation = None
                    best_score = -1.0
                    
                    for m in mutations:
                        if m["score"] > best_score and m["score"] > 0:
                            best_score = m["score"]
                            best_mutation = m
                    
                    print(f"[Main] Parent {parent}: Base Score = {base_score}, Best Mutation Score = {best_score}")
                    
                    if best_mutation and best_score > base_score:
                         print(f"[Main] NEW ELITE FOR {parent}: {base_score} -> {best_score} ({best_mutation['name']})")
                         skill_archive.update_elites(
                             best_mutation["mutation_dict"], 
                             best_mutation["mutation_code"], 
                             best_score, 
                             parent
                         )
                         skills_table.add_data(
                            i, best_mutation["name"], 
                            best_mutation["mutation_dict"].get("Skill Type", "N/A"), 
                            best_mutation["mutation_dict"].get("Mutation Description", "N/A"), 
                            best_mutation["mutation_code"], 
                            best_score, 
                            parent
                        )
                    else:
                        print(f"[Main] No improvement for {parent}.")
                        # Log failures
                        for m in mutations:
                            if parent in skill_archive.failed_elites:
                                skill_archive.failed_elites[parent].append(m["mutation_dict"])
                            else:
                                skill_archive.failed_elites[parent] = [m["mutation_dict"]]
            else:
                print("[Main] No mutation skills to evaluate.")

        else:
            print(f"Worker Failed: {worker_result.get('error')}")

        if (worker_result.get("status") == "success" and 
            (worker_result["results"]["novel"].get("code") or worker_result["results"]["mutation"].get("code"))):
             wandb.log({"discovered_skills": skills_table})

        # --- Save Checkpoint & Archive ---
        skill_archive.update_archive_history()
        
        trainer.skill_iteration += 1
        
        save_every_n = config.get("save_steps", 1)
        if (i + 1) % save_every_n == 0:
            save_checkpoint(trainer.model_path, train_state, i, trainer.persistent_global_counters, trainer.global_episode_counter)

        # Always save latest checkpoint (overwritten every iteration) so subprocesses load fresh weights
        save_checkpoint_latest(trainer.model_path_latest, train_state, i, trainer.persistent_global_counters, trainer.global_episode_counter)

        print(f"--- Saving archive history for iteration {i+1} ---")
        for history_type in ["base", "elite"]:
            history_data = getattr(skill_archive, f"{history_type}_skill_history")
            output_filename = f"{history_type}_skill_repertoire_history.json"
            output_path = os.path.join(trainer.experiment_path, output_filename)
            try:
                with open(output_path, 'w') as f:
                    json.dump(history_data, f, indent=2)
            except Exception as e:
                print(f"Could not save {history_type} skill history: {e}")
        
        try:
            with open(os.path.join(trainer.experiment_path, "failed_novel_skill_proposals_history.json"), 'w') as f:
                json.dump(skill_archive.failed_proposals_history, f, indent=2)
            with open(os.path.join(trainer.experiment_path, "failed_mutation_proposals_history.json"), 'w') as f:
                json.dump(skill_archive.failed_elites_history, f, indent=2)
        except Exception as e:
            print(f"Could not save failed history: {e}")

    print("\n" + "="*50)
    print("Parallel Run Complete.")
    print("="*50)
    wandb.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a config-based skill discovery experiment.")
    parser.add_argument("--config", type=str, required=True,
                        help="Method config: config/classic.yaml or config/extended.yaml.")
    parser.add_argument("--user_config", type=str, default=None,
                        help="User config (LLM endpoint, models, GPU, W&B), merged on top of --config. "
                             "See config/user.example.yaml.")
    args = parser.parse_args()

    config_data = load_config(args.config, args.user_config)
    missing = [k for k in USER_KEYS if k not in config_data]
    if missing:
        sys.exit(f"Error: missing config keys {missing}. Pass a user config with --user_config "
                 f"(copy config/user.example.yaml).")

    # Run the parallel process
    main_parallel(config=config_data)