"""Worker processes spawned by train.py.

Every worker runs in a fresh process (multiprocessing 'spawn') so that JAX/GPU
memory is released between the proposal, training and evaluation phases.
"""
import time
import os
import flax.serialization
from openai import OpenAI

from codesharp.archive import Archive
from codesharp.trainer import Trainer
from codesharp.sampler import SkillSampler
from codesharp.print_utils import print_syntax_error
from codesharp.envs import get_env_bundle


def setup_client(config):
    """OpenAI-compatible client (e.g. a vLLM server) used for every LLM call."""
    return OpenAI(
        base_url=config["openai_base_url"],
        api_key=config["openai_api_key"],
        timeout=config.get("openai_timeout", 600.0),
    )

def skill_proposal_worker(config, archive_state, iteration, mutation_parents, result_queue):
    """
    Unified worker for proposing both NOVEL skills and MUTATIONS.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = config.get("env_cuda_visible_devices", "0")

    try:
        print(f"[SkillWorker] Starting iteration {iteration}")

        # 1. Setup Client
        client = setup_client(config)
        
        # 2. Setup Archive
        skill_archive = Archive()
        skill_archive.initialise()
        skill_archive.load_state(archive_state)
        
        # 3. Sampler
        sampler = SkillSampler(config, client)
        
        # 4. Sample All (With Retries)
        print(f"[SkillWorker] Sampling novel skills and mutations for {len(mutation_parents)} parents...")

        results = None
        for attempt in range(3):
            print(f"[SkillWorker] Sampling Attempt {attempt + 1}/3")
            start_time = time.time()
            
            potential_results = sampler.sample_all(
                skill_repertoire=skill_archive.base_skill_code_repertoire,
                skill_dicts_repertoire=skill_archive.base_skill_repertoire,
                skill_performance=skill_archive.skill_performance,
                failed_proposals=skill_archive.failed_proposals,
                failed_elites=skill_archive.failed_elites,
                mutation_parents=mutation_parents,
            )
            
            print(f"[SkillWorker] Sampling finished in {time.time() - start_time:.2f}s")
            
            # Check if we got any skills
            has_novel = potential_results.get("novel", {}).get("code")
            has_mutation = potential_results.get("mutation", {}).get("code")
            
            if has_novel or has_mutation:
                results = potential_results
                break
            else:
                print(f"[SkillWorker] Warning: No skills proposed in attempt {attempt + 1}. Retrying...")
                
        if not results:
             print("[SkillWorker] Critical Error: Failed to propose any skills after 3 attempts.")
             result_queue.put({"status": "error", "error": "Max retries exceeded: No skills proposed after 3 attempts."})
             return

        
        # 5. Syntax Check & Refinement (for both types)
        final_results = {"novel": {}, "mutation": {}}
        
        # --- Novel ---
        novel_code = results["novel"]["code"]
        novel_dict = results["novel"]["dict"]

        if novel_code:
            succ, failed = skill_archive.syntax_check_new_proposals(novel_code, novel_dict)
            success_code = succ[0]
            success_dict = succ[1]
            proposal_idxs = succ[2]

            failed_code = failed[0]
            failed_dicts = failed[1]
            failed_errors = failed[2]

            if failed_code:

                print("[Novel] Attempting to fix skill proposal")
                for name in list(failed_code.keys()):
                    failed_candidate_code = {name: failed_code[name]}
                    failed_candidate_dict = {name: failed_dicts[name]}
                    failed_candidate_error = failed_errors[name]
                    print_syntax_error(name, failed_candidate_error)

                    for attempt in range(config.get("max_refinement_iterations", 3)):
                        refined_proposal, refined_proposal_dict = sampler.iterate_syntax_errors(
                                                                    skill_archive.base_skill_code_repertoire,
                                                                    failed_candidate_code,
                                                                    failed_candidate_dict, 
                                                                    failed_candidate_error)
                        
                        if not refined_proposal:
                            break

                        successful_proposal, failed_proposal = skill_archive.syntax_check_new_proposals(
                                                                                refined_proposal,
                                                                                refined_proposal_dict)
                        
                        # Unpack successful results: (code, dicts, idxs)
                        if successful_proposal[0]:
                            success_code[name] = successful_proposal[0][name]
                            success_dict[name] = successful_proposal[1][name]
                            proposal_idxs[name] = successful_proposal[2][name]
                            print(f"[Novel] Refinement successful for {name}")
                            break
                        
                        # Unpack failed results: (code, dicts, errors)
                        failed_candidate_code, failed_candidate_dict, new_error = failed_proposal
                        
                        if failed_candidate_code:
                            failed_candidate_error = failed_candidate_error + "\n" + new_error[name]
                            continue
            
            final_results["novel"]["code"] = success_code
            final_results["novel"]["dict"] = success_dict
            final_results["novel"]["idxs"] = proposal_idxs
            
        # --- Mutation ---
        mut_code = results["mutation"]["code"]
        mut_dict = results["mutation"]["dict"]

        if mut_code:
            succ, failed = skill_archive.syntax_check_new_proposals(mut_code, mut_dict, mutation=True)
            success_mutation_code = succ[0]
            success_mutation_dict = succ[1]
            mutation_idxs = succ[2]

            failed_code = failed[0]
            failed_dicts = failed[1]
            failed_errors = failed[2]
            if failed_code:

                print("[Mutation] Attempting to fix skill proposal")
                for name in list(failed_code.keys()):
                    failed_mutation_code = {name: failed_code[name]}
                    failed_mutation_dict = {name: failed_dicts[name]}
                    failed_mutation_error = failed_errors[name]

                    for attempt in range(config.get("max_refinement_iterations", 3)):
                        refined_proposal, refined_proposal_dict = sampler.iterate_syntax_errors(
                                                                    skill_archive.base_skill_code_repertoire,
                                                                    failed_mutation_code,
                                                                    failed_mutation_dict, 
                                                                    failed_mutation_error)

                        if not refined_proposal:
                            break

                        successful_mutation_proposal, failed_mutation_proposal = skill_archive.syntax_check_new_proposals(
                                                                                refined_proposal,
                                                                                refined_proposal_dict,
                                                                                mutation=True)
                        
                        if successful_mutation_proposal[0]:
                            success_mutation_code[name] = successful_mutation_proposal[0][name]
                            success_mutation_dict[name] = successful_mutation_proposal[1][name]
                            mutation_idxs[name] = successful_mutation_proposal[2][name]
                            print(f"[Mutation] Refinement successful for {name}")
                            break
                        
                        failed_mutation_code, failed_mutation_dict, new_error = failed_mutation_proposal
                        
                        if failed_mutation_code:
                            failed_mutation_error = failed_mutation_error + "\n" + new_error[name]
                            continue
        
            final_results["mutation"]["code"] = success_mutation_code
            final_results["mutation"]["dict"] = success_mutation_dict
            final_results["mutation"]["idxs"] = mutation_idxs
        
        result_queue.put({
            "status": "success",
            "results": final_results
        })
        print("[SkillWorker] Finished.")

    except Exception as e:
        import traceback
        traceback.print_exc()
        result_queue.put({"status": "error", "error": str(e)})

def mutation_evaluation_worker(config, archive_state, state_bytes, mutation_data, global_counters, result_queue):
    """
    Worker for evaluating a single mutation (or base skill) without training.
    mutation_data: {
        "name": str,
        "code": str,
        "dict": dict,
        "parent": str,
        "is_base": bool
    }
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = config.get("env_cuda_visible_devices", "0")
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

    try:
        # 1. Setup Archive
        skill_archive = Archive()
        skill_archive.initialise()
        skill_archive.load_state(archive_state)

        # 2. Setup Trainer
        # Disable checkpoint restore: state_bytes carries the authoritative latest model,
        # so we just need a fresh pytree template to deserialize into.
        eval_config = {**config, "restart_from_checkpoint": False}
        env_bundle = get_env_bundle(eval_config)
        trainer = Trainer(eval_config, skill_archive, env_bundle=env_bundle)
        train_state = trainer.initialise()
        trainer.persistent_global_counters = global_counters  # Transfer the current global counters correctly
        if state_bytes is not None:
            train_state = flax.serialization.from_bytes(train_state, state_bytes)

        # 4. Evaluate
        print(f"[EvalWorker] Evaluating {mutation_data['name']} (Parent: {mutation_data['parent']})")
        
        score = trainer.evaluate_mutation_no_train(
            train_state,
            mutation_data["code"] if not mutation_data["is_base"] else None, # Pass None if base skill (it's already in archive)
            mutation_data["parent"], # The skill name to evaluate
            mutation_data["dict"],
            config["eval_mutation_episodes"]
        )
        
        result_queue.put({
            "status": "success",
            "name": mutation_data["name"],
            "score": score,
            "parent": mutation_data["parent"],
            "is_base": mutation_data["is_base"],
            "mutation_dict": mutation_data["dict"],
            "mutation_code": mutation_data["code"]
        })
        print(f"[EvalWorker] Finished {mutation_data['name']}: {score}")
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        result_queue.put({"status": "error", "error": str(e), "name": mutation_data["name"]})

def training_worker(config, archive_state, state_bytes, global_counters, skill_iteration, global_episode, result_queue):
    """
    Worker for running the training loop.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = config.get("env_cuda_visible_devices", "0")
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

    try:
        print("[TrainWorker] Starting training worker...")

        # 1. Setup Archive
        skill_archive = Archive()
        skill_archive.initialise()
        skill_archive.load_state(archive_state)

        # 2. Setup Trainer
        # Disable checkpoint restore: state_bytes carries the authoritative latest model,
        # so we just need a fresh pytree template to deserialize into.
        train_config = {**config, "restart_from_checkpoint": False}
        env_bundle = get_env_bundle(train_config)
        trainer = Trainer(train_config, skill_archive, env_bundle=env_bundle)

        # Initialize template state
        current_train_state = trainer.initialise()
        trainer.skill_iteration = skill_iteration
        trainer.global_episode_counter = global_episode
        
        # Restore from bytes
        if state_bytes is not None:
            print("[TrainWorker] Restoring train_state from bytes")
            current_train_state = flax.serialization.from_bytes(current_train_state, state_bytes)
        else:
            print("[TrainWorker] Starting with fresh train_state")

        trainer.persistent_global_counters = global_counters

        # 3. Run Training
        print("[TrainWorker] Running skill_training...")
        new_train_state, new_global_counters, skill_success_rates = trainer.skill_training(current_train_state)
        
        # 4. Return Result
        # Serialize to bytes
        new_state_bytes = flax.serialization.to_bytes(new_train_state)
        
        result_queue.put({
            "status": "success",
            "state_bytes": new_state_bytes,
            "global_counters": new_global_counters,
            "global_episode": trainer.global_episode_counter,
            "skill_success_rates": skill_success_rates
        })
        print("[TrainWorker] Training finished.")
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        result_queue.put({"status": "error", "error": str(e)})

def batch_evaluation_worker(config, archive_state, state_bytes, candidate_proposals, candidate_dicts, global_counters, skill_iteration, global_episode, result_queue):
    """
    Worker for evaluating a batch of NOVEL skills. Training here only serves the
    evaluation: the resulting agent state is discarded.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = config.get("env_cuda_visible_devices", "0")
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

    try:
        print("[BatchEvalWorker] Starting batch evaluation...")

        # 1. Setup Archive
        skill_archive = Archive()
        skill_archive.initialise()
        skill_archive.load_state(archive_state)

        # 2. Setup Trainer
        # Disable checkpoint restore: state_bytes carries the authoritative latest model,
        # so we just need a fresh pytree template to deserialize into.
        eval_config = {**config, "restart_from_checkpoint": False}
        env_bundle = get_env_bundle(eval_config)
        trainer = Trainer(eval_config, skill_archive, env_bundle=env_bundle)
        train_state = trainer.initialise()
        trainer.persistent_global_counters = global_counters  # Transfer the current global counters correctly
        trainer.skill_iteration = skill_iteration
        trainer.global_episode_counter = global_episode

        if state_bytes is not None:
            train_state = flax.serialization.from_bytes(train_state, state_bytes)

        # 3. Run Evaluation
        print(f"[BatchEvalWorker] Evaluating {list(candidate_proposals.keys())}")
        results_map, _, _, _ = trainer.skill_batch_evaluation(train_state, candidate_proposals, candidate_dicts)

        result_queue.put({
            "status": "success",
            "results": results_map,
        })
        print("[BatchEvalWorker] Finished.")
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        result_queue.put({"status": "error", "error": str(e)})
