"""Trainer: PPO training on the skill archive, evaluation of novel skills and mutations, checkpoints."""
import os
import time
import numpy as np
import jax
import jax.numpy as jnp
import functools
from flax.training import checkpoints

from codesharp.wrappers import LoggingState, print_craftax_achievement_rates, _ACH_IDX_TO_NAME
from codesharp.agent import PPO_Transformer
from codesharp.logging_utils import log_episode_csv, log_achievement_csv
from codesharp.envs import get_variant


def save_checkpoint(model_path, train_state, skill_iteration, logging_state, episode):
    """Saves an archive checkpoint that is kept permanently (every nth step)."""
    ckpt = {
        "train_state": train_state,
        "skill_iteration": skill_iteration,
        "episode": episode,
        "logging_state": logging_state,
    }
    checkpoints.save_checkpoint(
        ckpt_dir=model_path,
        target=ckpt,
        step=skill_iteration,
        overwrite=True,
        keep=20
    )
    print(f"✅ Saved archive checkpoint at skill iteration {skill_iteration}")


def save_checkpoint_latest(model_path_latest, train_state, skill_iteration, logging_state, episode):
    """Saves the 'latest' checkpoint, overwritten every iteration to always have fresh weights."""
    ckpt = {
        "train_state": train_state,
        "skill_iteration": skill_iteration,
        "episode": episode,
        "logging_state": logging_state,
    }
    checkpoints.save_checkpoint(
        ckpt_dir=model_path_latest,
        target=ckpt,
        step=skill_iteration,
        overwrite=True,
        keep=1
    )
    print(f"✅ Saved latest checkpoint at skill iteration {skill_iteration}")


class Trainer:
    def __init__(self, config, skill_archive, env_bundle):
        self.config = config
        self.skill_archive = skill_archive
        self.env_bundle = env_bundle
        self.experiment_path = "experiments/" + self.config["run_name"]
        os.makedirs(self.experiment_path, exist_ok=True)
        model_path = os.path.join(self.experiment_path, "model")
        os.makedirs(model_path, exist_ok=True)
        self.model_path = os.path.abspath(model_path)
        model_path_latest = os.path.join(self.experiment_path, "model_latest")
        os.makedirs(model_path_latest, exist_ok=True)
        self.model_path_latest = os.path.abspath(model_path_latest)
        self.persistent_global_counters = None
        self.global_episode_counter = 0

    def initialise(self):
        b = self.env_bundle
        self.env, self.env_params = b["make_env"](self.config)

        # Env-specific classes and logging helpers (see codesharp/envs.py)
        self._SkillEnvWrapper = b["SkillEnvWrapper"]
        self._SkillSuccessLogger = b["SkillSuccessLogger"]
        self._AutoResetSkillWrapper = b["AutoResetSkillWrapper"]
        self._BatchSkillEnvWrapper = b["BatchSkillEnvWrapper"]
        self._make_logging_state = b["make_logging_state"]
        self._get_global_counters = b["get_global_counters"]
        self._create_synced_input_state = b["create_synced_input_state"]
        self._transfer_global_stats = b["transfer_global_stats"]
        self._compute_increments = b["compute_increments"]
        self._aggregate_logging_state = b["aggregate_logging_state"]

        key = jax.random.PRNGKey(self.config["seed"])
        
        self.num_envs = self.config["num_envs"]
        self.num_episodes = self.config["num_episodes"]
        self.config["steps_per_episode"] = (self.config["total_train_steps"] // self.config["num_episodes"])
        self.config["num_updates"] = self.config["steps_per_episode"] // self.config["num_steps"] // self.config["num_envs"]

        key, subkey = jax.random.split(key)
        action_dim = self.env.num_actions
        
        if self.config["model"] != "transformer":
            raise ValueError(f"Model '{self.config['model']}' not defined (only 'transformer' is supported).")
        self.agent = PPO_Transformer(action_dim, self.config)
        train_state = self.agent.init(subkey, self.num_envs, self.env, self.env_params, self.config["max_grad"], self.config["learning_rate"], self.config["skill_embedding_dim"])

        # Ensure train_state.step is int32
        train_state = train_state.replace(step=jnp.array(train_state.step, dtype=jnp.int32))

        if self.config["restart_from_checkpoint"]:
            dummy_logging_state = self._make_logging_state(num_skills=1)
            target_ckpt = {
                "train_state": train_state, 
                "skill_iteration": 0, 
                "episode": 0,
                "logging_state": dummy_logging_state
            }
            # Prefer model_latest (most recent), fall back to model (archive)
            load_dir = self.config.get("load_from_dir")
            if load_dir:
                # If user specified a dir, check for model_latest first
                latest_path = os.path.join(load_dir, "model_latest")
                archive_path = os.path.join(load_dir, "model")
                if os.path.isdir(latest_path) and os.listdir(latest_path):
                    restore_path = latest_path
                elif os.path.isdir(archive_path):
                    restore_path = archive_path
                else:
                    restore_path = load_dir
            else:
                # Default: prefer latest over archive
                if os.path.isdir(self.model_path_latest) and os.listdir(self.model_path_latest):
                    restore_path = self.model_path_latest
                else:
                    restore_path = self.model_path
            restore_path = os.path.abspath(restore_path)  # orbax requires absolute paths
            if checkpoints.latest_checkpoint(restore_path) is None:
                raise FileNotFoundError(f"restart_from_checkpoint is set but there is no checkpoint in {restore_path}")
            print(f"[Checkpoint] Restoring from: {restore_path}")
            ckpt = checkpoints.restore_checkpoint(restore_path, target=target_ckpt)
            train_state = ckpt["train_state"]
            self.skill_iteration = ckpt["skill_iteration"] + 1
            self.start_episode = ckpt["episode"] + 1
            self.persistent_global_counters = ckpt["logging_state"]
            print(f"✅ Restored from checkpoint at skill iteration {ckpt['skill_iteration']}")
        else:
            self.skill_iteration = 0
            self.start_episode = 1
            self.persistent_global_counters = None
        
        self.global_episode_counter = self.start_episode - 1

        return train_state

    def _enforce_runner_state_types(self, runner_state):
        """Explicitly casts every element of runner_state so the jitted train step is not recompiled."""
        (train_state, env_state, wrapper_state, logging_state,
         memories, memories_mask, memories_mask_idx,
         obs, done, steps, key) = runner_state

        # 1. Train State Step
        train_state = train_state.replace(step=train_state.step.astype(jnp.int32))
        # 2. Logging State -> cast each field with correct dtype
        logging_state = LoggingState(
            attempts=logging_state.attempts.astype(jnp.int32),
            successes=logging_state.successes.astype(jnp.int32),
            prev_active=logging_state.prev_active.astype(jnp.int32),
            success_recorded_for_active=logging_state.success_recorded_for_active.astype(jnp.int32),
            sampled_attempts=logging_state.sampled_attempts.astype(jnp.int32),
            sampled_successes=logging_state.sampled_successes.astype(jnp.int32),
            sampled_branch=logging_state.sampled_branch.astype(jnp.int32),
            env_rewards=logging_state.env_rewards.astype(jnp.int32),
            num_episodes_done=logging_state.num_episodes_done.astype(jnp.int32),
            num_dungeon_achieved=logging_state.num_dungeon_achieved.astype(jnp.int32),
            total_achievements_completed=logging_state.total_achievements_completed.astype(jnp.int32),
            total_craftax_score=logging_state.total_craftax_score.astype(jnp.float32),
            per_achievement_counts=logging_state.per_achievement_counts.astype(jnp.int32),
        )
        # 3. Arrays
        memories = memories.astype(jnp.float32)
        memories_mask = memories_mask.astype(jnp.bool_)
        memories_mask_idx = memories_mask_idx.astype(jnp.int32)
        obs = obs.astype(jnp.float32)
        done = done.astype(jnp.bool_)
        steps = steps.astype(jnp.int32).reshape(())  # Ensure scalar

        return (train_state, env_state, wrapper_state, logging_state,
                memories, memories_mask, memories_mask_idx,
                obs, done, steps, key)

    def _run_skill_iteration(self, iteration_skill_repertoire, iteration_elite_skill_repertoire, train_state, num_train_episodes, eval_skill_idxs=(-1,), csv_prefix=""):
        """Trains the agent for `num_train_episodes` on the given repertoire.

        eval_skill_idxs: skill indices that are up-weighted when sampling goals
        (used to evaluate newly proposed skills); (-1,) means none.
        csv_prefix: prefix of the stats/achievements CSV files ("eval_" for skill evaluation runs).
        """
        key = train_state.key

        skill_env = self._SkillEnvWrapper(
            self.env,
            iteration_skill_repertoire,
            iteration_elite_skill_repertoire,
            reset_on_skill_end=self.config["reset_on_skill_end"],
            reward_scaling=self.config["reward_scaling"],
            squared_reward=self.config["squared_reward"],
            max_skill_steps=self.config["max_skill_steps"],
            opportunistic_sampling=self.config["opportunistic_sampling"],
            eval_skill_idxs=eval_skill_idxs,
        )
        skill_logger = self._SkillSuccessLogger(skill_env)
        auto_reset_env = self._AutoResetSkillWrapper(skill_logger)
        wrapper = self._BatchSkillEnvWrapper(auto_reset_env, self.num_envs)

        old_global_counters = self.persistent_global_counters
        old_num_skills = old_global_counters.attempts.shape[0] if old_global_counters is not None else 0
        new_num_skills = skill_env.num_skills

        self.persistent_global_counters_candidate = self._make_logging_state(new_num_skills)

        if old_global_counters is not None:
            if old_num_skills != new_num_skills:
                print(f"Transferring stats from old state ({old_num_skills} skills) to new state ({new_num_skills} skills)")
            self.persistent_global_counters_candidate = self._transfer_global_stats(
                old_global_counters, self.persistent_global_counters_candidate, old_num_skills, new_num_skills
            )

        per_env_trackers = wrapper.make_initial_logging_states()
        initial_input_state = self._create_synced_input_state(
            self.persistent_global_counters_candidate,
            per_env_trackers,
            self.num_envs
        )
        key, subkey = jax.random.split(key)

        obs, env_state, wrapper_state, output_logging_state = wrapper.reset(
            subkey, self.env_params, initial_input_state
        )
        per_env_increments = self._compute_increments(output_logging_state, initial_input_state)
        total_increments = self._aggregate_logging_state(per_env_increments)
        self.persistent_global_counters_candidate = jax.tree.map(lambda p, i: p + i, self.persistent_global_counters_candidate, total_increments)

        logging_state_for_runner = self._create_synced_input_state(
            self.persistent_global_counters_candidate,
            output_logging_state,
            self.num_envs
        )
        key, subkey = jax.random.split(key)
        skip_train = False
        
        memories=jnp.zeros((self.num_envs, self.config["window_mem"], self.config["num_layers"], self.config["embed_size"]), dtype=jnp.float32)
        memories_mask=jnp.zeros((self.num_envs, self.config["num_heads"], 1, self.config["window_mem"]+1), dtype=jnp.bool_)
        memories_mask_idx= (jnp.zeros((self.num_envs), dtype=jnp.int32) + (self.config["window_mem"]+1)).astype(jnp.int32)

        runner_state = (train_state, env_state, wrapper_state, logging_state_for_runner, memories, memories_mask, memories_mask_idx, obs, jnp.zeros((self.num_envs), dtype=jnp.bool_), jnp.array(0, dtype=jnp.int32), subkey)

        train_fn = functools.partial(self.agent.train,
                    env=wrapper,
                    network=self.agent.actor_critic,
                    env_params=self.env_params,
                    config=self.config)
        train_fn = jax.jit(train_fn)

        # --- PRE-LOOP ENFORCEMENT ---
        runner_state = self._enforce_runner_state_types(runner_state)

        iteration_success_rates = []
        
        for episode in range(1, num_train_episodes + 1):
            self.global_episode_counter += 1
            start_time = time.time()
            
            print(f"\n=== Skill Iteration {self.skill_iteration}. Episode {episode} (Global: {self.global_episode_counter})")

            # --- TRAIN STEP ---
            input_logging_state = runner_state[3]
            runner_state, metric = train_fn(runner_state)
            # ------------------
            
            # Unpack
            (train_state, env_state, wrapper_state, output_logging_state,
             memories, memories_mask, memories_mask_idx,
             obs, done, steps, key) = runner_state

            steps_per_env = self.config["num_steps"] * self.config["num_updates"]
            total_steps = steps_per_env * self.num_envs
            print(f"Steps this episode: {steps_per_env} per env | {total_steps} total across {self.num_envs} envs")

            # Global Counters Calculation
            input_global_counters = self._get_global_counters(input_logging_state, self.num_envs)

            per_env_increments = self._compute_increments(output_logging_state, input_logging_state)
            total_increments = self._aggregate_logging_state(per_env_increments)

            self.persistent_global_counters_candidate = jax.tree.map(lambda x, y: x + y, input_global_counters, total_increments)

            next_input_logging_state = self._create_synced_input_state(
                self.persistent_global_counters_candidate,
                output_logging_state,
                self.num_envs
            )

            # Repack
            runner_state = (train_state, env_state, wrapper_state, next_input_logging_state,
                            memories, memories_mask, memories_mask_idx,
                            obs, done, steps, key)
            
            # --- POST-LOOP ENFORCEMENT (Crucial for next iteration) ---
            runner_state = self._enforce_runner_state_types(runner_state)
            
            print(f"Iteration {self.skill_iteration} with episode {episode} done in {time.time() - start_time} seconds")
            
            # Logging Logic
            episode_logging_state_for_csv = self._create_synced_input_state(
                self.persistent_global_counters_candidate, output_logging_state, self.num_envs
            )
            step_logging_state_for_csv = self._create_synced_input_state(
                total_increments, output_logging_state, self.num_envs
            )
            all_time_stats, episode_stats = log_episode_csv(
                self.global_episode_counter, skill_env.skill_names, 
                episode_logging_state_for_csv, step_logging_state_for_csv, self.experiment_path,
                filename=f"{csv_prefix}stats.csv",
            )
            
            # --- Achievement tracking ---
            # Per-training-episode increments, so rates reflect only this episode.
            _is_classic = (get_variant(self.config) == "classic")

            print(f"\n=== Craftax{'Classic' if _is_classic else ''} "
                  f"Achievement Success Rates (this episode) ===")
            print_craftax_achievement_rates(total_increments)

            num_eps = int(jax.device_get(total_increments.num_episodes_done))
            counts = np.asarray(jax.device_get(total_increments.per_achievement_counts))

            # Build name list: classic = indices 0-21, extended = all valid indices.
            if _is_classic:
                from craftax.craftax_classic.constants import Achievement as _AchClass
                _ach_idx_to_name_classic = {a.value: a.name for a in _AchClass}
                _ach_names = [_ach_idx_to_name_classic[i] for i in range(len(_AchClass))]
                _ach_counts = counts[:len(_AchClass)]
            else:
                _ach_names = [_ACH_IDX_TO_NAME[i] for i in sorted(_ACH_IDX_TO_NAME)]
                _ach_counts = [counts[i] for i in sorted(_ACH_IDX_TO_NAME) if i < len(counts)]

            _avg = sum(int(c) for c in _ach_counts) / num_eps if num_eps > 0 else 0.0
            print(f"  Avg achievements/episode: {_avg:.2f}")

            log_achievement_csv(
                self.experiment_path, self.global_episode_counter,
                num_eps, _ach_counts, _ach_names,
                filename=f"{csv_prefix}achievements.csv",
            )

            # Stop early once every skill is solved reliably
            stats_for_episode = episode_stats.get("stats", [])
            valid_rates = [stat["sampled_success_rate"] for stat in stats_for_episode if stat.get("sampled_success_rate") is not None]
            target = 0.75
            if valid_rates and all(rate > target for rate in valid_rates):
                skip_train = True
                break
        
        iteration_success_rates.append(all_time_stats.get("stats", []))

        return train_state, iteration_success_rates, skip_train
    
    def skill_training(self, train_state):
        # Get skills repertoire for current iteration
        iteration_skill_repertoire = self.skill_archive.base_skill_code_repertoire
        iteration_elite_skill_repertoire = self.skill_archive.elite_skill_code_repertoire

        # Train the agent on the current set of skills
        train_state, success_rates, _ = self._run_skill_iteration(iteration_skill_repertoire, iteration_elite_skill_repertoire, train_state, self.config["training_skill_episodes"])
            
        self.persistent_global_counters = self.persistent_global_counters_candidate
        return train_state, self.persistent_global_counters, success_rates

    def skill_batch_evaluation(self, train_state, candidate_proposals, candidate_dicts):
        candidate_skill_repertoire = self.skill_archive.base_skill_code_repertoire.copy()
        
        # Add all candidates to the repertoire
        eval_skill_idxs = []
        for name, code in candidate_proposals.items():
            candidate_skill_repertoire[name] = code
            idx = int(candidate_dicts[name].get("Skill Index", -1))
            if idx >= 0:
                eval_skill_idxs.append(idx)
        elite_skill_repertoire = self.skill_archive.elite_skill_code_repertoire

        # Clone agent to not influence actual training
        train_state_eval = jax.tree_util.tree_map(lambda x: x, train_state)

        # Train on new skills to see if they are learnable
        candidate_train_state, valid_rates, skip_train = self._run_skill_iteration(
            candidate_skill_repertoire, elite_skill_repertoire, train_state_eval, 
            self.config["eval_skill_episodes"], eval_skill_idxs=tuple(eval_skill_idxs), csv_prefix="eval_"
        )
        
        results = {}
        
        for name in candidate_proposals.keys():
            # Success rate on the candidate over all evaluation episodes
            final_rates = [
                rate["sampled_success_rate"] for rate in valid_rates[-1]
                if rate["skill_name"] == name and rate.get("sampled_success_rate") is not None
            ]
            final_success_rate = final_rates[0] if final_rates else 0.0
            
            skill_accepted = final_success_rate > self.config["success_rate_margin"]
            results[name] = {
                "accepted": skill_accepted,
                "score": final_success_rate
            }

        return results, candidate_train_state, self.persistent_global_counters_candidate, skip_train
    
    def evaluate_mutation_no_train(self, train_state, candidate_mutation, parent_skill_name, mutation_dict, num_episodes):
        """
        Evaluates a mutation (or base skill) without training.
        Returns the mean success rate.
        """
        # Prepare repertoire
        candidate_base_repertoire = self.skill_archive.base_skill_code_repertoire.copy()
        candidate_elite_repertoire = self.skill_archive.elite_skill_code_repertoire.copy()
        
        # If it's a mutation, update the elite repertoire
        if candidate_mutation:
             candidate_elite_repertoire[parent_skill_name] = candidate_mutation
             
        eval_skill_idx = int(mutation_dict.get("Skill Index", -1))
        
        key = train_state.key
        
        # Setup Env
        skill_env = self._SkillEnvWrapper(
            self.env,
            candidate_base_repertoire,
            candidate_elite_repertoire,
            reset_on_skill_end=self.config["reset_on_skill_end"],
            reward_scaling=self.config["reward_scaling"],
            squared_reward=self.config["squared_reward"],
            max_skill_steps=self.config["max_skill_steps"],
            eval_skill_idxs=(eval_skill_idx,),
        )
        skill_logger = self._SkillSuccessLogger(skill_env)
        auto_reset_env = self._AutoResetSkillWrapper(skill_logger)
        wrapper = self._BatchSkillEnvWrapper(auto_reset_env, self.num_envs)

        # Init Logging
        # We don't need global counters for this ephemeral eval
        dummy_global = self._make_logging_state(skill_env.num_skills)
        per_env_trackers = wrapper.make_initial_logging_states()
        initial_input_state = self._create_synced_input_state(dummy_global, per_env_trackers, self.num_envs)
        
        key, subkey = jax.random.split(key)
        obs, env_state, wrapper_state, output_logging_state = wrapper.reset(subkey, self.env_params, initial_input_state)
        
        # Capture the state after reset to calculate increments later
        start_logging_state = output_logging_state

        # Prepare Runner State
        memories=jnp.zeros((self.num_envs, self.config["window_mem"], self.config["num_layers"], self.config["embed_size"]), dtype=jnp.float32)
        memories_mask=jnp.zeros((self.num_envs, self.config["num_heads"], 1, self.config["window_mem"]+1), dtype=jnp.bool_)
        memories_mask_idx= (jnp.zeros((self.num_envs), dtype=jnp.int32) + (self.config["window_mem"]+1)).astype(jnp.int32)

        runner_state = (train_state, env_state, wrapper_state, start_logging_state, memories, memories_mask, memories_mask_idx, obs, jnp.zeros((self.num_envs), dtype=jnp.bool_), jnp.array(0, dtype=jnp.int32), subkey)

        eval_step_fn = functools.partial(self.agent.eval_step, env=wrapper, env_params=self.env_params)
        eval_step_fn = jax.jit(eval_step_fn)

        # Run one training episode's worth of steps per env
        steps_to_run = self.config["steps_per_episode"] // self.num_envs

        def _scan_step(runner_state, _):
            new_runner_state, _ = eval_step_fn(runner_state)
            return new_runner_state, None

        final_runner_state, _ = jax.lax.scan(_scan_step, runner_state, None, steps_to_run)
        final_logging_state = final_runner_state[3]

        # Calculate Increments
        # We want the difference between final and start
        # Note: LoggingState fields are arrays.
        
        sampled_successes_inc = final_logging_state.sampled_successes - start_logging_state.sampled_successes
        sampled_attempts_inc = final_logging_state.sampled_attempts - start_logging_state.sampled_attempts
        
        # Aggregate over envs
        total_sampled_successes = jnp.sum(sampled_successes_inc, axis=0)
        total_sampled_attempts = jnp.sum(sampled_attempts_inc, axis=0)
        
        # Get rate for our skill
        try:
            skill_idx = skill_env.skill_names.index(parent_skill_name)
            successes = total_sampled_successes[skill_idx]
            attempts = total_sampled_attempts[skill_idx]
            rate = successes / (attempts + 1e-8)
            return float(rate)
        except ValueError:
            print(f"Skill {parent_skill_name} not found in env.")
            return 0.0
