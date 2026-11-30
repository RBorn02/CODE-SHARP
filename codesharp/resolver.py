"""SkillEnvWrapper: walks the goal skill's program to the active prerequisite skill, samples goals and computes skill rewards."""
import jax
import jax.numpy as jnp
import numpy as np
from typing import NamedTuple, Tuple

from codesharp.skill_loader import load_skills_from_functions_dict

class StepInfo(NamedTuple):
    done: jnp.ndarray           # episode_done: skill or Craftax episode ended (used by AutoReset)
    env_reward: jnp.ndarray     # raw environment reward
    skill_terminated: jnp.ndarray  # skill completed or timed out
    env_done: jnp.ndarray       # raw Craftax episode done (player died / step limit)

class WrapperState(NamedTuple):
    key: jnp.ndarray
    sampled_skill_idx: jnp.ndarray
    active_skill_idx: jnp.ndarray
    active_skill_embedding: jnp.ndarray
    reward_sum: jnp.ndarray
    activated_skills: jnp.ndarray
    solved_in_episode: jnp.ndarray
    active_skill_step_count: jnp.ndarray

class SkillEnvWrapper:
    def __init__(self, base_env, base_skills_dict: dict,
                elite_skills_dict,
                reset_on_skill_end: bool = False,
                reward_scaling: bool = True,
                squared_reward: bool = False,
                top_k: int = 20,
                opportunistic_sampling: bool = True,
                max_skill_steps: int = 2000,
                eval_skill_idxs: Tuple[int] = (-1,)):

        self.reset_on_skill_end = reset_on_skill_end
        self.reward_scaling = reward_scaling
        self.squared_reward = squared_reward
        self.top_k = top_k
        self.opportunistic_sampling = opportunistic_sampling
        self.max_skill_steps = max_skill_steps
        
        print("✅ SkillEnvWrapper initialized.")

        # Infer Craftax variant from the actual base env and propagate to
        # skill_loader so the compiled skill classes import the matching
        # Craftax modules (extended vs classic).
        from codesharp.envs import detect_variant_from_env
        _variant = detect_variant_from_env(base_env)
        print(f"   Detected Craftax variant: {_variant}")

        # 1. Load Base Skills
        base_fns, skill_names, skill_idxs, skill_embeddings, base_instances = (
            load_skills_from_functions_dict(base_skills_dict)
        )

        sorted_data = sorted(
            zip(skill_idxs, skill_embeddings, skill_names, base_instances),
            key=lambda x: x[0]
        )
        sorted_skill_idxs, emb, sorted_skill_names, sorted_base_instances = zip(*sorted_data)
        print(sorted_skill_names)
        self.skill_embeddings = jnp.array(emb)
        self.num_skills = len(sorted_skill_idxs)
        self.skill_idxs = jnp.array(sorted_skill_idxs) 
        self.sorted_skill_idxs_py = sorted_skill_idxs 

        self.skill_names = sorted_skill_names
        self.base_env = base_env
        self.sorted_base_instances = sorted_base_instances

        # Handle multiple eval skills
        internal_idxs = []
        for idx in eval_skill_idxs:
            if idx >= 0:
                # searchsorted returns array, cast to int
                internal_idxs.append(int(jnp.searchsorted(self.skill_idxs, idx)))
            else:
                internal_idxs.append(-1)
        self.eval_skill_idxs = tuple(internal_idxs)

        # 2. Load Elite Skills
        ext_to_base = {idx: inst for idx, inst in zip(self.sorted_skill_idxs_py, self.sorted_base_instances)}
        
        if elite_skills_dict:
            _, _, elite_ext_idxs, _, elite_insts_raw = load_skills_from_functions_dict(elite_skills_dict)
            ext_to_elite = {int(idx): inst for idx, inst in zip(elite_ext_idxs, elite_insts_raw)}
        else:
            ext_to_elite = {}
        
        elite_instances_aligned = []
        has_elite_list = []

        for ext_idx in self.sorted_skill_idxs_py:
            ext_idx_int = int(ext_idx)
            if ext_idx_int in ext_to_elite:
                elite_instances_aligned.append(ext_to_elite[ext_idx_int])
                has_elite_list.append(True)
            else:
                elite_instances_aligned.append(ext_to_base[ext_idx_int])
                has_elite_list.append(False)
        
        self.sorted_elite_instances = tuple(elite_instances_aligned)
        self.has_elite_mask = jnp.array(has_elite_list)

        # 3. Create Mega-Switches
        all_instances = self.sorted_base_instances + self.sorted_elite_instances
        self.max_conds = max([len(s.cond_fns) for s in all_instances], default=0)
        
        # Base
        self.base_cond_branch = self._create_condition_branch(self.sorted_base_instances)
        self.base_prereq_branch = self._create_prereq_branch(self.sorted_base_instances)
        self.base_finalize_branch = self._create_finalize_branch(self.sorted_base_instances)

        # Elite
        self.elite_cond_branch = self._create_condition_branch(self.sorted_elite_instances)
        self.elite_prereq_branch = self._create_prereq_branch(self.sorted_elite_instances)
        self.elite_finalize_branch = self._create_finalize_branch(self.sorted_elite_instances)
        
        self.resolve_skill_fn = jax.jit(self._resolve_active_skill_logic)

        # 4. Prereq Matrix
        self.prereq_matrix = self._build_prereq_matrix(self.sorted_base_instances, self.sorted_skill_idxs_py)

        # 5. JIT Entry Points
        self.reset_fn = jax.jit(self._reset_fn, static_argnames=('base_env',))
        self.step_fn = jax.jit(self._step_fn, static_argnames=(
            'base_env', 'reset_on_skill_end', 'top_k',
            'reward_scaling', 'squared_reward', 'opportunistic_sampling', 'max_skill_steps', 'eval_skill_idxs'
        ))

    # =========================================================================
    # Switch Generators
    # =========================================================================
    def _create_condition_branch(self, instance_list):
        # Guard: if no skills, return a fallback that always returns True.
        if not instance_list or self.max_conds == 0:
            return lambda idx, cond_idx, p, c: jnp.bool_(True)
        def make_skill_cond_switch(inst):
            conds = inst.cond_fns
            def dummy_true(states): return jnp.bool_(True)
            # Ensure at least one branch (max_conds >= 1 here)
            padded_conds = list(conds) + [dummy_true] * (self.max_conds - len(conds))
            return lambda c_idx, p, c: jax.lax.switch(c_idx, padded_conds, (p, c))
        skill_branches = [make_skill_cond_switch(inst) for inst in instance_list]
        def _global_cond_switch(idx, cond_idx, p, c):
            return jax.lax.switch(idx, skill_branches, cond_idx, p, c)
        return _global_cond_switch

    def _create_prereq_branch(self, instance_list):
        # Guard: if no skills, return a fallback that signals no prerequisite.
        if not instance_list or self.max_conds == 0:
            return lambda idx, cond_idx, p, c: (-1, 0.0, False)
        def make_skill_prereq_switch(inst):
            fns = inst.prereq_fns
            def dummy_prereq(states): return (-1, 0.0, False)
            # Ensure at least one branch (max_conds >= 1 here)
            padded_fns = list(fns) + [dummy_prereq] * (self.max_conds - len(fns))
            return lambda c_idx, p, c: jax.lax.switch(c_idx, padded_fns, (p, c))
        skill_branches = [make_skill_prereq_switch(inst) for inst in instance_list]
        def _global_prereq_switch(idx, cond_idx, p, c):
            return jax.lax.switch(idx, skill_branches, cond_idx, p, c)
        return _global_prereq_switch

    def _create_finalize_branch(self, instance_list):
        # Guard: if no skills, return a fallback with neutral finalize output.
        if not instance_list:
            return lambda idx, p, c: (-1, 0.0, False)
        branches = [lambda p, c, inst=inst: inst._finalize(p, c) for inst in instance_list]
        return lambda idx, p, c: jax.lax.switch(idx, branches, p, c)

    # =========================================================================
    # The Iterative Backoff Resolver
    # =========================================================================

    def _resolve_active_skill_logic(self, target_internal_idx, prev_state, cur_state):
        
        def to_internal(ext_idx):
            ext_idx = jnp.array(ext_idx, dtype=jnp.int32)
            # searchsorted requires compatible types
            return jax.lax.cond(
                ext_idx == -1, 
                lambda: -1, 
                lambda: jnp.searchsorted(self.skill_idxs, ext_idx)
            )

        # --- Outer Loop: Retries ---
        # State: (blocked_elite_mask, restart_needed, final_idx, final_reward, final_done)
        init_blocked = jnp.zeros(self.num_skills, dtype=jnp.bool_)
        outer_init = (init_blocked, True, -1, 0.0, False)

        def outer_cond(val):
            _, restart_needed, _, _, _ = val
            return restart_needed

        def outer_body(val):
            blocked_elite_mask, _, _, _, _ = val
            
            # --- Inner Loop: Traversal ---
            init_visited = jnp.zeros(self.num_skills, dtype=jnp.bool_)
            
            # Stack stores: [Skill_Idx] if Elite used, [-1] if Base used.
            stack_size = self.num_skills + 5
            init_stack = jnp.full((stack_size,), -1, dtype=jnp.int32)
            init_ptr = 0
            
            # State: (curr_idx, visited, stack, ptr, found_leaf, is_done, final_rew, cycle_detected)
            inner_init = (target_internal_idx, init_visited, init_stack, init_ptr, False, False, 0.0, False)

            def inner_cond(inner_val):
                _, _, _, _, found_leaf, is_done, _, cycle_detected = inner_val
                return jnp.logical_and(
                    jnp.logical_not(cycle_detected),
                    jnp.logical_and(jnp.logical_not(found_leaf), jnp.logical_not(is_done))
                )

            def inner_body(inner_val):
                curr_idx, visited, stack, ptr, _, _, _, _ = inner_val

                # Fail Fast: Check if we walked into a cycle
                is_cycle = visited[curr_idx]
                
                def handle_cycle(_):
                    return (curr_idx, visited, stack, ptr, False, False, 0.0, True) 

                def handle_node(_):
                    new_visited = visited.at[curr_idx].set(True)

                    # Decision
                    has_elite = self.has_elite_mask[curr_idx]
                    is_blocked = blocked_elite_mask[curr_idx]
                    use_elite = jnp.logical_and(has_elite, jnp.logical_not(is_blocked))

                    # Record History
                    stack_val = jax.lax.select(use_elite, curr_idx, -1)
                    new_stack = stack.at[ptr].set(stack_val)
                    new_ptr = ptr + 1

                    # Check Success
                    res_base = self.base_finalize_branch(curr_idx, prev_state, cur_state)
                    res_elite = self.elite_finalize_branch(curr_idx, prev_state, cur_state)
                    _, reward, success = jax.tree.map(
                        lambda b, e: jax.lax.select(use_elite, e, b), res_base, res_elite
                    )
                    
                    is_target = (curr_idx == target_internal_idx)
                    target_finished = jnp.logical_and(is_target, success)

                    # Scan
                    init_scan = (False, -1)

                    def scan_fn(carry, cond_i):
                        found_unmet, next_idx = carry
                        
                        # Check Logic
                        met_b = self.base_cond_branch(curr_idx, cond_i, prev_state, cur_state)
                        met_e = self.elite_cond_branch(curr_idx, cond_i, prev_state, cur_state)
                        is_met = jax.lax.select(use_elite, met_e, met_b)
                        
                        # Get Prereq
                        pre_b = self.base_prereq_branch(curr_idx, cond_i, prev_state, cur_state)
                        pre_e = self.elite_prereq_branch(curr_idx, cond_i, prev_state, cur_state)
                        pre_ext, _, _ = jax.tree.map(
                            lambda b, e: jax.lax.select(use_elite, e, b), pre_b, pre_e
                        )
                        
                        pre_int = to_internal(pre_ext)
                        has_pre = (pre_ext != -1)

                        is_unmet = jnp.logical_not(is_met)
                        should_update = jnp.logical_and(is_unmet, jnp.logical_not(found_unmet))
                        
                        new_found = jnp.logical_or(found_unmet, is_unmet)
                        new_next = jax.lax.select(should_update,
                                                  jax.lax.select(has_pre, pre_int, -1),
                                                  next_idx)
                        return (new_found, new_next), None

                    (has_unmet, child_idx), _ = jax.lax.scan(scan_fn, init_scan, jnp.arange(self.max_conds))

                    return jax.lax.cond(
                        target_finished,
                        lambda: (curr_idx, new_visited, new_stack, new_ptr, True, True, reward, False),
                        lambda: jax.lax.cond(
                            has_unmet,
                            lambda: jax.lax.cond(
                                child_idx != -1,
                                lambda: (child_idx, new_visited, new_stack, new_ptr, False, False, 0.0, False),
                                lambda: (curr_idx, new_visited, new_stack, new_ptr, True, False, 0.0, False)
                            ),
                            lambda: (curr_idx, new_visited, new_stack, new_ptr, True, False, 0.0, False)
                        )
                    )

                return jax.lax.cond(is_cycle, handle_cycle, handle_node, None)

            res = jax.lax.while_loop(inner_cond, inner_body, inner_init)
            final_idx, _, final_stack, _, _, final_done, final_rew, cycle_found = res
            
            # --- Blame Assignment ---
            stack_valid_mask = (final_stack != -1)
            stack_indices = jnp.arange(stack_size)
            valid_positions = jnp.where(stack_valid_mask, stack_indices, -1)
            top_idx = jnp.max(valid_positions) 
            
            # Identify culprit
            skill_to_block = jax.lax.select(top_idx != -1, final_stack[top_idx], -1)
            can_block = (skill_to_block != -1)
            
            # Update Blocklist
            new_blocked_mask = blocked_elite_mask.at[skill_to_block].set(
                jax.lax.select(jnp.logical_and(cycle_found, can_block), True, blocked_elite_mask[skill_to_block])
            )
            
            new_restart = jnp.logical_and(cycle_found, can_block)
            
            return (new_blocked_mask, new_restart, final_idx, final_rew, final_done)

        # Run Outer Loop
        final_state = jax.lax.while_loop(outer_cond, outer_body, outer_init)
        _, _, idx, rew, done = final_state
        
        return idx, rew, done


    # =========================================================================
    # Helpers
    # =========================================================================

    def _build_prereq_matrix(self, sorted_skill_instances, sorted_skill_idxs_py):
        print("🔧 Building dynamic prerequisite matrix...")
        all_prereq_branch_indices = []
        sorted_skill_idxs_np = np.array(sorted_skill_idxs_py)

        for inst in sorted_skill_instances:
            skill_prereqs = []
            parent_skill_index = getattr(inst, 'parent_skill_index', -1)

            if hasattr(inst, 'prereq_fns'):
                for prereq_fn in inst.prereq_fns:
                    try:
                        p_idx, _, _ = prereq_fn((None, None))
                        if p_idx >= 0 and p_idx != parent_skill_index:
                            skill_prereqs.append(p_idx)
                    except:
                        pass

            prereqs_np = np.array(list(set(skill_prereqs)), dtype=np.int32)
            prereq_branch_indices = np.searchsorted(sorted_skill_idxs_np, prereqs_np)
            all_prereq_branch_indices.append(prereq_branch_indices)

        max_len = max((len(arr) for arr in all_prereq_branch_indices), default=0)
        prereq_matrix = []
        for arr in all_prereq_branch_indices:
            padded = np.full((max_len,), -1, dtype=np.int32)
            if len(arr) > 0:
                padded[:len(arr)] = arr
            prereq_matrix.append(padded)

        print(f"✅ Prereq matrix built. Shape: ({len(prereq_matrix)}, {max_len})")
        return jnp.array(prereq_matrix)

    def reset(self, key, env_params, logging_state):
        return self.reset_fn(key, env_params, logging_state, self.base_env)

    def step(self, env_state, action, env_params, wrapper_state, logging_state):
        return self.step_fn(
            env_state, action, env_params, wrapper_state, logging_state, 
            self.base_env, self.reset_on_skill_end, self.top_k,
            self.reward_scaling, self.squared_reward, self.opportunistic_sampling, self.max_skill_steps, self.eval_skill_idxs
        )

    # =========================================================================
    # JIT Impls
    # =========================================================================

    def _reset_fn(self, key, env_params, logging_state, base_env):
        key, sample_key = jax.random.split(key)
        sampled_internal_idx = self._sample_skill_for_reset(sample_key)
        obs, env_state = base_env.reset_env(key, env_params)

        active_internal_idx, _, _ = self.resolve_skill_fn(sampled_internal_idx, env_state, env_state)
        
        act_emb = self.skill_embeddings[active_internal_idx]
        obs = jnp.concatenate([obs.ravel(), act_emb.ravel()]).ravel()

        wrapper_state = WrapperState(
            key=key,
            sampled_skill_idx=sampled_internal_idx.astype(jnp.int32),
            active_skill_idx=active_internal_idx.astype(jnp.int32),
            active_skill_embedding=act_emb,
            reward_sum=jnp.array(0.0, dtype=jnp.float32),
            activated_skills=jnp.zeros(self.num_skills, dtype=jnp.float32),
            solved_in_episode=jnp.zeros(self.num_skills, dtype=jnp.int32),
            active_skill_step_count=jnp.array(0, dtype=jnp.int32)
        )
        return obs, env_state, wrapper_state

    def _sample_skill_for_reset(self, key):
        sampled_ext = jax.random.choice(key, self.skill_idxs)
        return jnp.searchsorted(self.skill_idxs, sampled_ext)

    def _step_fn(self, prev_env_state, action, env_params, wrapper_state, logging_state, 
                 base_env, reset_on_skill_end, top_k, reward_scaling, 
                 squared_reward, opportunistic_sampling, max_skill_steps, eval_skill_idxs):
        
        key, subkey = jax.random.split(wrapper_state.key)
        
        # 1. Environment Step
        # base_env must be the NoAutoReset Craftax variant: when `done`, env_state here
        # must be the true terminal state so finalize_branch can see transitions on the
        # last step (an auto-reset env returns a fresh-reset state instead, which used
        # to be masked by reverting to prev_env_state — silently dropping any
        # skill/achievement completed on the episode's final step).
        obs, env_state, env_reward, done, info = base_env.step_env(subkey, prev_env_state, action, env_params)

        # =====================================================================
        # CLEAN REWARD LOGIC START
        # =====================================================================
        
        # Identify the skill the agent *just* attempted
        prev_active_idx = wrapper_state.active_skill_idx.astype(jnp.int32)

        # 2. Check the result of ONLY that specific skill
        res_base = self.base_finalize_branch(prev_active_idx, prev_env_state, env_state)
        res_elite = self.elite_finalize_branch(prev_active_idx, prev_env_state, env_state)
        
        should_use_elite = self.has_elite_mask[prev_active_idx]
        
        # Extract (idx, reward, success) from the correct branch
        _, skill_reward, skill_success = jax.tree.map(
            lambda b, e: jax.lax.select(should_use_elite, e, b), 
            res_base, res_elite
        )

        # 3. Filter for "First Time Completion"
        # We check if this specific skill index was already marked done in this cycle
        was_already_active = wrapper_state.activated_skills[prev_active_idx] == 1.0
        
        # A "Fresh Success" is one that succeeded now, but wasn't done before
        is_fresh_success = jnp.logical_and(skill_success, jnp.logical_not(was_already_active))
        
        # 4. Calculate Final Reward
        # If fresh success, take the reward. Otherwise 0.0.
        raw_reward = jax.lax.select(is_fresh_success, skill_reward, 0.0)


        # 5. Reward Scaling (Applied to the fresh reward)
        attempts = logging_state.sampled_attempts
        successes = logging_state.sampled_successes
        attempts = jnp.sum(attempts, axis=tuple(range(attempts.ndim - 1)))
        successes = jnp.sum(successes, axis=tuple(range(successes.ndim - 1)))
        
        success_rate = jnp.where(attempts > 10, successes / attempts, 0.0)
        # Prevent division by zero / extreme scaling
        safe_rate = jnp.maximum(success_rate[prev_active_idx], 1e-6)
        
        scale_factor = jax.lax.cond(squared_reward,
            lambda: ((jnp.minimum(1.0 / safe_rate, 5.0))**2),
            lambda: jnp.minimum(1.0 / safe_rate, 10.0)
        )
        
        final_reward = jax.lax.cond(reward_scaling, 
                                    lambda: scale_factor * raw_reward, 
                                    lambda: raw_reward)

        # =====================================================================
        # PLANNING LOGIC (RESOLVER)
        # =====================================================================

        # 6. Ask Resolver: "What do we do NEXT?"
        next_active_idx, goal_raw_reward, sampled_skill_completed = self.resolve_skill_fn(
            wrapper_state.sampled_skill_idx, prev_env_state, env_state
        )

        # Goal completion bonus: when the goal completes while a prereq is prev_active,
        # was_already_active suppresses the prereq's reward and the goal gets nothing.
        # Add the goal's own reward (from the resolver) scaled by the goal's success rate.
        # Guard with prev_active_idx != sampled_skill_idx to avoid double-counting the
        # normal case where the goal was directly active.
        sampled_skill_idx = wrapper_state.sampled_skill_idx.astype(jnp.int32)
        goal_safe_rate = jnp.maximum(success_rate[sampled_skill_idx], 1e-6)
        goal_scale = jax.lax.cond(squared_reward,
            lambda: (jnp.minimum(1.0 / goal_safe_rate, 5.0)) ** 2,
            lambda: jnp.minimum(1.0 / goal_safe_rate, 10.0),
        )
        goal_bonus = jax.lax.cond(reward_scaling, lambda: goal_scale * goal_raw_reward, lambda: goal_raw_reward)
        final_reward = final_reward + jax.lax.select(
            jnp.logical_and(sampled_skill_completed, prev_active_idx != sampled_skill_idx),
            goal_bonus,
            0.0,
        )

        # 7. Update State
        
        # Update activated_skills: Mark the current skill as 1 if it succeeded (fresh or not)
        activated_skills_updated = wrapper_state.activated_skills.at[prev_active_idx].set(
             jnp.where(skill_success, 1.0, wrapper_state.activated_skills[prev_active_idx])
        )
        
        # If the TARGET skill is done, we reset the mask so skills can be rewarded again next time
        final_activated_skills = jnp.where(sampled_skill_completed, 
                                           jnp.zeros_like(activated_skills_updated), 
                                           activated_skills_updated)

        # 8. Resample Logic (Standard)
        skill_timeout_detected = (wrapper_state.active_skill_step_count + 1) > max_skill_steps

        if reset_on_skill_end:
            episode_done = jnp.logical_or(sampled_skill_completed, done)
            episode_done = jnp.logical_or(episode_done, skill_timeout_detected)
            new_sampled_internal, no_skills_left = wrapper_state.sampled_skill_idx, jnp.array(False)
        else:
            episode_done = done
            key, sample_key = jax.random.split(key)
            
            operand = (sample_key, logging_state, prev_env_state, env_state, 
                       wrapper_state.sampled_skill_idx, wrapper_state.solved_in_episode, 
                       opportunistic_sampling, eval_skill_idxs)
            
            # Fresh success resets the patience window — don't timeout the same step progress is made.
            should_resample = jnp.logical_or(
                sampled_skill_completed,
                jnp.logical_and(skill_timeout_detected, jnp.logical_not(is_fresh_success))
            )

            new_sampled_internal, no_skills_left = jax.lax.cond(
                should_resample,
                lambda op: self._sample_skill_for_step(*op, top_k=top_k),
                lambda op: (op[4], jnp.array(False)),
                operand
            )

        episode_done = jnp.logical_or(episode_done, no_skills_left)

        # Update solved_in_episode (Persists for the whole episode)
        solved_in_episode_updated = wrapper_state.solved_in_episode.at[prev_active_idx].set(
            jnp.where(skill_success, 1, wrapper_state.solved_in_episode[prev_active_idx])
        )
        final_solved = jnp.where(done, jnp.zeros_like(solved_in_episode_updated), solved_in_episode_updated)

        # 9. Next Active Skill (Update based on new sample if needed)
        # If we just switched sampled skills, we resolve again to find the start of the new tree
        next_active_internal, _, _ = self.resolve_skill_fn(new_sampled_internal, prev_env_state, env_state)

        # 10. Steps & Obs
        # Counter tracks steps since last fresh sub-skill success (patience window).
        # Reset on: any fresh success anywhere in the goal tree (progress), or timeout (avoid re-timeout).
        # Active skill label changes no longer reset the counter — flip-flopping drains it steadily.
        prev_step_count = wrapper_state.active_skill_step_count
        force_reset_count = jnp.logical_or(is_fresh_success, skill_timeout_detected)

        current_step_count = jax.lax.cond(force_reset_count, lambda: jnp.array(0, dtype=jnp.int32), lambda: prev_step_count + 1)
        
        reward_sum = wrapper_state.reward_sum + jnp.where(sampled_skill_completed, 1.0, 0.0)
        active_skill_embedding = self.skill_embeddings[next_active_internal]
        obs = jnp.concatenate([obs.ravel(), active_skill_embedding.ravel()]).ravel()
        
        skill_terminated = jnp.logical_or(sampled_skill_completed, skill_timeout_detected)
        info = StepInfo(done=episode_done, env_reward=env_reward, skill_terminated=skill_terminated, env_done=done)

        wrapper_state = WrapperState(
            key=key,
            sampled_skill_idx=new_sampled_internal.astype(jnp.int32),
            active_skill_idx=next_active_internal.astype(jnp.int32),
            active_skill_embedding=active_skill_embedding,
            reward_sum=reward_sum,
            activated_skills=final_activated_skills,
            solved_in_episode=final_solved,
            active_skill_step_count=current_step_count
        )

        return obs, env_state, final_reward, sampled_skill_completed, episode_done, info, wrapper_state

    def _sample_skill_for_step(self, key, logging_state, previous_env_state, current_env_state, 
                               just_completed_skill_internal, solved_in_episode, opportunistic_sampling=False, 
                               eval_skill_idxs=(-1,), top_k=20):

        attempts = logging_state.sampled_attempts
        successes = logging_state.sampled_successes
        attempts = jnp.sum(attempts, axis=tuple(range(attempts.ndim - 1)))
        successes = jnp.sum(successes, axis=tuple(range(successes.ndim - 1)))
        success_rates = jnp.where(attempts > 0, successes / attempts, 1.0)

        # Curriculum base weight: inverse share of goal-sampling frequency. Sampling a
        # skill raises its own attempts share, which lowers its weight, so the
        # curriculum is self-limiting.
        weights = 1.0 / (jnp.maximum(attempts / (jnp.sum(attempts) + 1e-6), 0.005))

        def check_one_skill(idx, prev, cur):
            _, _, is_done = self.base_finalize_branch(idx, prev, cur)
            return is_done

        already_done_mask = jax.vmap(check_one_skill, in_axes=(0, None, None))(
            jnp.arange(self.num_skills), previous_env_state, current_env_state
        )

        def calculate_cumulative_props(_):
            success_rates_padded = jnp.append(success_rates, 1.0)
            prereq_success_matrix = success_rates_padded[self.prereq_matrix]
            prereq_done_mask_padded = jnp.append(already_done_mask, True)
            prereq_is_done_matrix = prereq_done_mask_padded[self.prereq_matrix]
            final_success_matrix = jnp.where(prereq_is_done_matrix, prereq_success_matrix, 1.0)
            cum_prereq_props = jnp.prod(final_success_matrix, axis=1)
            return weights / (cum_prereq_props + 1e-6)

        # Either opportunistic sampling or uniform sampling
        weights = jax.lax.cond(opportunistic_sampling, calculate_cumulative_props, lambda _: jnp.ones(self.num_skills, dtype=jnp.float32), None)

        def update_weights_scan(w, idx):
            return jax.lax.cond(
                idx >= 0,
                lambda: w.at[idx].set(w[idx] * 3.0),
                lambda: w
            ), None

        weights, _ = jax.lax.scan(update_weights_scan, weights, jnp.array(eval_skill_idxs))
        initial_probs = weights / (jnp.sum(weights) + 1e-6)

        just_completed_mask = (jnp.arange(self.num_skills) == just_completed_skill_internal)
        solved_in_episode_mask = (solved_in_episode > 0)
        exclusion_mask = jnp.logical_or(solved_in_episode_mask, already_done_mask)
        exclusion_mask = jnp.logical_or(exclusion_mask, just_completed_mask)
        valid_probs = initial_probs * jnp.logical_not(exclusion_mask)
        prob_sum = jnp.sum(valid_probs)
        
        no_valid_skills_left = prob_sum <= 1e-6
        final_valid_probs = jnp.where(prob_sum > 1e-6, valid_probs / prob_sum, jnp.ones_like(valid_probs) / self.num_skills)
        
        # --- Top K Filtering ---
        safe_k = min(top_k, self.num_skills)
        top_vals, top_idxs = jax.lax.top_k(final_valid_probs, safe_k)
        
        # Initialize zero mask
        top_k_mask = jnp.zeros_like(final_valid_probs)
        # Scatter 1.0 at top indices
        top_k_mask = top_k_mask.at[top_idxs].set(1.0)
        
        # Apply mask and renormalize
        masked_probs = final_valid_probs * top_k_mask
        masked_sum = jnp.sum(masked_probs)
        
        final_masked_probs = jnp.where(masked_sum > 1e-6, masked_probs / masked_sum, jnp.ones_like(masked_probs) / self.num_skills)

        sampled_internal = jax.lax.cond(
            opportunistic_sampling,
            lambda _: jax.random.choice(key, jnp.arange(self.num_skills), p=final_masked_probs),
            lambda _: jax.random.choice(key, jnp.arange(self.num_skills), p=final_valid_probs),
            None
        )
        return sampled_internal, no_valid_skills_left