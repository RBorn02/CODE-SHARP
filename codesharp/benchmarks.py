"""Policy-in-code benchmarks for Craftax (Extended).

An LLM writes a `BenchmarkSolver` skill that composes skills from the archive
(generate_policies.py). The wrappers below run the goal-conditioned
agent with that policy as the target skill and track, per episode, which of the
benchmark's ordered milestones were reached (codesharp/benchmark_eval.py).
"""
import jax
import jax.numpy as jnp
import numpy as np

from typing import NamedTuple
from functools import partial

from codesharp.skill_loader import load_skills_from_functions_dict

from craftax.craftax.constants import Achievement, ACHIEVEMENT_REWARD_MAP, BlockType, ItemType


# State checks used by the milestone definitions below
@partial(jax.jit, static_argnames=("radius", "check_items"))
def exists_local_object(
    current_state,
    object_type: int,
    radius: int = 2,
    check_items: bool = False,
) -> jnp.bool_:
    """Checks if an object exists within a square radius around the agent in specified layers.
    To check for ItemTypes, set check map to false"""
    player_x, player_y = current_state.player_position
    map_data = current_state.map[current_state.player_level]
    item_map_data = current_state.item_map[current_state.player_level]
    H, W = map_data.shape

    # Generate all offsets in the square [-radius, radius]
    dx = jnp.arange(-radius, radius + 1)
    dy = jnp.arange(-radius, radius + 1)
    offsets = jnp.stack(jnp.meshgrid(dx, dy, indexing="ij"), axis=-1).reshape(-1, 2)

    def check_offset(delta, map_layer):
        nx, ny = player_x + delta[0], player_y + delta[1]
        in_bounds = (nx >= 0) & (nx < H) & (ny >= 0) & (ny < W)
        return jnp.where(in_bounds, map_layer[nx, ny] == object_type, False)

    found = jnp.array(False, dtype=jnp.bool_)
    
    if check_items:
        matches_item = jax.vmap(check_offset, in_axes=(0, None))(offsets, item_map_data)
        found = jnp.logical_or(found, jnp.any(matches_item))    
        
    else:
        matches_map = jax.vmap(check_offset, in_axes=(0, None))(offsets, map_data)
        found = jnp.logical_or(found, jnp.any(matches_map))
        
    return found


@jax.jit
def exists_stationary_object(
    current_state,
    object_type: int,
) -> jnp.bool_:
    """Checks if a map block of `object_type` is within 2 tiles (square radius) of the agent."""
    return exists_local_object(current_state, object_type, radius=2, check_items=False)

NUM_CRAFTAX_ACHIEVEMENTS = len(Achievement)

# Milestones shown to the LLM when it writes the policy for each benchmark.
benchmark_description_dict = {
    "crafting_benchmark": [
        "craft_wood_pickaxe",
        "craft_stone_pickaxe",
        "craft_iron_pickaxe",
        "craft_iron_sword",
        "craft_iron_armour",
    ],
    "composite_benchmark": [
        "craft_wood_pickaxe",
        "craft_stone_pickaxe",
        "craft_stone_sword",
        "craft_torches",
        "craft_arrows",
        "collect_sapling",
        "descend_to_dungeon",
        "find_potion",
        "kill_two_dungeon_mob",
        "ascend_to_overworld",
        "eat_food",
    ],
    "navigation_benchmark": [
        "descend_to_dungeon",
        "kill_8_dungeon_monsters",
        "descend_to_gnomish_mines",
        "kill_8_gnomish_mines_monsters",
        "descend_to_sewers",
        "find_enchantment_table",
    ],
    "mines_composite_benchmark": [
        "craft_wood_pickaxe",
        "craft_stone_pickaxe",
        "craft_torches",
        "descend_to_dungeon",
        "kill_8_dungeon_monsters",
        "descend_to_gnomish_mines",
        "place_torch",
        "kill_bat",
        "drink_water",
        "find_diamond",
    ],
}


class LoggingState(NamedTuple):
    episodes: jax.Array
    milestone_successes: jax.Array
    episode_successes: jax.Array
    is_started: jax.Array
    total_achievements_completed: jax.Array
    total_craftax_score: jax.Array
    achievement_counts: jax.Array


class WrapperState(NamedTuple):
    key: jax.random.PRNGKey
    milestone_idx: int
    prev_milestone_idx: int
    step: int
    # Tracks which conditions of the root policy have ever been true
    high_level_mask: jax.Array
    # Currently active skill index
    active_skill_idx: int


class BaseBenchmarkWrapper:
    """Runs the archive's skills with the LLM-written policy (the skill with the
    highest index) as the fixed target; subclasses define the milestones."""

    def __init__(self,
                 base_env,
                 base_skills_dict,
                 elite_skills_dict=None,
                 max_eval_steps=4000):

        self.base_env = base_env
        self.base_skills_dict = base_skills_dict
        self.elite_skills_dict = elite_skills_dict
        self.max_eval_steps = max_eval_steps
        print("✅ BaseBenchmarkWrapper initialized.")

        # 1. Load Base Skills
        base_fns, skill_names, skill_idxs, skill_embeddings, base_instances = (
            load_skills_from_functions_dict(base_skills_dict)
        )

        sorted_data = sorted(
            zip(skill_idxs, skill_embeddings, skill_names, base_instances),
            key=lambda x: x[0]
        )
        sorted_skill_idxs, emb, sorted_skill_names, sorted_base_instances = zip(*sorted_data)

        self.skill_embeddings = jnp.array(emb)
        self.num_skills = len(sorted_skill_idxs)
        self.skill_idxs = jnp.array(sorted_skill_idxs)
        self.sorted_skill_idxs_py = sorted_skill_idxs

        self.skill_names = sorted_skill_names
        self.sorted_base_instances = sorted_base_instances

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

        # 6. Condition functions defining milestones to achieve in the benchmark environment. Need to be implemented by the user
        self.milestone_conditions = []

    # =========================================================================
    # Switch Generators
    # =========================================================================
    def _create_condition_branch(self, instance_list):
        def dummy_true(states): return jnp.bool_(True)
        
        def make_skill_cond_switch(inst):
            conds = inst.cond_fns
            # Use default argument to capture conds by value, not reference
            padded_conds = tuple(list(conds) + [dummy_true] * (self.max_conds - len(conds)))
            def inner_switch(c_idx, p, c, _padded=padded_conds):
                return jax.lax.switch(c_idx, _padded, (p, c))
            return inner_switch
        
        skill_branches = [make_skill_cond_switch(inst) for inst in instance_list]
        def _global_cond_switch(idx, cond_idx, p, c):
            return jax.lax.switch(idx, skill_branches, cond_idx, p, c)
        return _global_cond_switch

    def _create_prereq_branch(self, instance_list):
        def make_skill_prereq_switch(inst):
            fns = inst.prereq_fns
            def dummy_prereq(states): return (-1, 0.0, False)
            padded_fns = list(fns) + [dummy_prereq] * (self.max_conds - len(fns))
            return lambda c_idx, p, c: jax.lax.switch(c_idx, padded_fns, (p, c))
        skill_branches = [make_skill_prereq_switch(inst) for inst in instance_list]
        def _global_prereq_switch(idx, cond_idx, p, c):
            return jax.lax.switch(idx, skill_branches, cond_idx, p, c)
        return _global_prereq_switch

    def _create_finalize_branch(self, instance_list):
        branches = [lambda p, c, inst=inst: inst._finalize(p, c) for inst in instance_list]
        return lambda idx, p, c: jax.lax.switch(idx, branches, p, c)

    # =========================================================================
    # The Iterative Backoff Resolver (restricted by high_level_mask)
    # =========================================================================

    def _resolve_active_skill_logic(self, target_internal_idx, prev_state, cur_state, high_level_mask):
        
        def to_internal(ext_idx):
            ext_idx = jnp.array(ext_idx, dtype=jnp.int32)
            
            def lookup():
                internal_idx = jnp.searchsorted(self.skill_idxs, ext_idx)
                # Validate the skill actually exists at this position
                in_bounds = internal_idx < self.num_skills
                actual_ext_idx = jax.lax.cond(
                    in_bounds,
                    lambda: self.skill_idxs[internal_idx],
                    lambda: jnp.array(-999, dtype=jnp.int32)  # Sentinel for out of bounds
                )
                matches = (actual_ext_idx == ext_idx)
                
                return jax.lax.select(matches, internal_idx, jnp.array(-1, dtype=jnp.int32))
            
            return jax.lax.cond(
                ext_idx == -1, 
                lambda: jnp.array(-1, dtype=jnp.int32), 
                lookup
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
                        is_met_physically = jax.lax.select(use_elite, met_e, met_b)
                        
                        # --- Check Latching Mask ---
                        # Only apply mask if we are evaluating the Top-Level Policy
                        is_root = (curr_idx == target_internal_idx)
                        is_latched = jax.lax.select(is_root, high_level_mask[cond_i], False)
                        
                        # It is met if physics say so OR history says so
                        is_met = jnp.logical_or(is_met_physically, is_latched)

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
    
    def _get_current_milestone(self, env_state, prev_milestone_idx):
        num_milestones = len(self.milestone_conditions)
        
        # If already completed all, stay there
        is_done = (prev_milestone_idx >= num_milestones)
        
        def check_next():
            is_met = jax.lax.switch(prev_milestone_idx, self.milestone_conditions, env_state)
            return jax.lax.select(is_met, prev_milestone_idx + 1, prev_milestone_idx)

        return jax.lax.cond(is_done, lambda: prev_milestone_idx, check_next)
    
    def _get_reward(self, new_milestone_idx, prev_milestone_idx):
        # Reward is the number of newly completed milestones
        diff = new_milestone_idx - prev_milestone_idx
        return jnp.maximum(diff, 0).astype(jnp.float32)

    def _update_high_level_mask(self, prev_mask, prev_env_state, cur_env_state):
        # Identify the root skill (last one added)
        root_skill_idx = jnp.searchsorted(self.skill_idxs, self.skill_idxs[-1])
        
        # Check which conditions are CURRENTLY met physically
        def check_cond(i):
            return self.base_cond_branch(root_skill_idx, i, prev_env_state, cur_env_state)
            
        current_met_mask = jax.vmap(check_cond)(jnp.arange(self.max_conds))
        
        # A condition can be latched if:
        # 1. It was already latched (prev_mask[i] = True), OR
        # 2. It is currently met (current_met_mask[i] = True) AND all previous conditions are latched
        #
        # We use a scan to propagate the "all previous latched" constraint sequentially.
        
        def scan_fn(all_prev_latched, i):
            was_latched = prev_mask[i]
            is_met_now = current_met_mask[i]
            
            # Can latch this condition if: already latched OR (all previous are latched AND currently met)
            can_latch = jnp.logical_or(was_latched, jnp.logical_and(all_prev_latched, is_met_now))
            
            # For the next condition, "all previous latched" is True only if this one is now latched
            next_all_latched = can_latch
            
            return next_all_latched, can_latch
        
        # Start with all_prev_latched=True (no conditions before index 0)
        _, new_mask = jax.lax.scan(scan_fn, True, jnp.arange(self.max_conds))
        
        return new_mask
    
    # =========================================================================
    # Reset / Step
    # =========================================================================

    def reset(self, key, env_params):
        return self._reset_fn(key, env_params, self.base_env)

    def step(self, env_state, action, env_params, wrapper_state):
        return self._step_fn(env_state, action, env_params, wrapper_state, self.base_env, self.max_eval_steps)

    def _reset_fn(self, key, env_params, base_env):
        key, subkey = jax.random.split(key)
        obs, env_state = base_env.reset(key, env_params)
        
        # Initialize mask as all False
        init_mask = jnp.zeros(self.max_conds, dtype=jnp.bool_)
        
        # Immediate update (in case we spawn in a state that satisfies condition 1)
        # Note: calling update logic with prev=state, cur=state
        high_level_mask = self._update_high_level_mask(init_mask, env_state, env_state)
        
        milestone_idx = self._get_current_milestone(env_state, 0).astype(jnp.int32)

        # The LLM policy is the last skill (highest index) and is the fixed target
        parent_skill_idx = jnp.searchsorted(self.skill_idxs, self.skill_idxs[-1])
        active_skill_idx, _, _ = self.resolve_skill_fn(parent_skill_idx, env_state, env_state, high_level_mask)

        act_emb = self.skill_embeddings[active_skill_idx]
        obs = jnp.concatenate([obs.ravel(), act_emb.ravel()]).ravel()

        step = 0
        wrapper_state = WrapperState(
            key=key,
            milestone_idx=milestone_idx,
            prev_milestone_idx=milestone_idx,
            step=step,
            high_level_mask=high_level_mask,
            active_skill_idx=active_skill_idx
        )
        
        return obs, env_state, wrapper_state
    
    def _step_fn(self, prev_env_state, action, env_params, wrapper_state,
                 base_env, max_eval_steps):
        
        key, subkey = jax.random.split(wrapper_state.key)
        obs, env_state, env_rewards, done, info = base_env.step(subkey, prev_env_state, action, env_params)
        
        # UPDATE THE MASK
        new_mask = self._update_high_level_mask(wrapper_state.high_level_mask, prev_env_state, env_state)

        milestone_idx = self._get_current_milestone(env_state, wrapper_state.milestone_idx)
        milestone_reward = self._get_reward(milestone_idx, wrapper_state.milestone_idx)
        reward = milestone_reward

        # The LLM policy is the last skill (highest index) and is the fixed target
        parent_skill_idx = jnp.searchsorted(self.skill_idxs, self.skill_idxs[-1])
        active_skill_idx, _, _ = self.resolve_skill_fn(parent_skill_idx, prev_env_state, env_state, new_mask)

        act_emb = self.skill_embeddings[active_skill_idx]
        obs = jnp.concatenate([obs.ravel(), act_emb.ravel()]).ravel()

        step = wrapper_state.step + 1
        num_milestones = len(self.milestone_conditions)
        task_completed = (milestone_idx == num_milestones) 
        episode_timeout = jnp.logical_or(done, step >= max_eval_steps)
        # Use milestone_reward for completion check (episode ends when final milestone is reached)
        episode_completed = jnp.logical_and(milestone_reward > 0, task_completed)
        episode_done = jnp.logical_or(episode_timeout, episode_completed)
        
        wrapper_state = WrapperState(
            key=key,
            milestone_idx=milestone_idx,
            prev_milestone_idx=wrapper_state.milestone_idx,
            step=step,
            high_level_mask=new_mask,
            active_skill_idx=active_skill_idx
        )

        return obs, env_state, reward, episode_done, info, wrapper_state


class BenchmarkingLoggingWrapper:
    def __init__(self, benchmark_env):
        self.benchmark_env = benchmark_env
        self.num_milestones = len(self.benchmark_env.milestone_conditions)
    
    def reset(self, key, env_params, logging_state):
        return self._reset_fn(key, env_params, self.benchmark_env, logging_state)

    def step(self, env_state, action, env_params, wrapper_state, logging_state):
        return self._step_fn(env_state, action, env_params, wrapper_state, logging_state, self.benchmark_env)

    def _reset_fn(self, key, env_params, benchmark_env, logging_state):
        obs, env_state, wrapper_state = benchmark_env.reset(key, env_params)

        episodes = logging_state.episodes
        milestone_successes = logging_state.milestone_successes
        episode_successes = logging_state.episode_successes
        is_started = logging_state.is_started
        total_achievements_completed = logging_state.total_achievements_completed
        total_craftax_score = logging_state.total_craftax_score

        # Only increment episodes and accumulate successes if not the very first reset
        new_episodes = jax.lax.select(
            is_started,
            episodes + 1,
            episodes
        )

        new_milestone_successes = jax.lax.select(
            is_started,
            milestone_successes + episode_successes,
            milestone_successes
        )

        new_logging_state = LoggingState(
            episodes=new_episodes,
            milestone_successes=new_milestone_successes,
            episode_successes=jnp.zeros_like(milestone_successes),
            is_started=jnp.ones_like(is_started),
            total_achievements_completed=total_achievements_completed,
            total_craftax_score=total_craftax_score,
            achievement_counts=logging_state.achievement_counts,
        )

        return obs, env_state, wrapper_state, new_logging_state
    
    
    def _step_fn(self, env_state, action, env_params, wrapper_state, logging_state, benchmark_env):
        prev_env_state = env_state
        obs, env_state, reward, done, info, wrapper_state = benchmark_env.step(
            prev_env_state, action, env_params, wrapper_state,
        )

        # Check if milestone_idx has changed
        milestone_has_changed = jnp.logical_not(wrapper_state.milestone_idx == wrapper_state.prev_milestone_idx)

        # Check if change in milstones also lead to a reward
        rewarding_change = jnp.logical_and(reward > 0, milestone_has_changed)

        # Check if milestone_idx has already been recorded as success this episode
        already_success = logging_state.episode_successes[wrapper_state.prev_milestone_idx]

        # Check if all previous milestones have been completed
        # A milestone is only valid if all preceding milestones are already successful
        # Use mask-based approach for JAX compatibility (can't use dynamic slicing in JIT)
        num_milestones = logging_state.episode_successes.shape[0]
        milestone_indices = jnp.arange(num_milestones)
        prev_mask = milestone_indices < wrapper_state.prev_milestone_idx
        # For positions in the mask, check if they're successful; for positions outside, treat as True
        prev_successes_masked = jnp.where(prev_mask, logging_state.episode_successes > 0, True)
        all_prev_completed = jnp.all(prev_successes_masked)

        # Update successes for current episode - require all previous milestones to be completed
        new_episode_successes = jax.lax.cond(
            jnp.logical_and(
                jnp.logical_and(jnp.logical_not(already_success), rewarding_change),
                all_prev_completed
            ),
            lambda: logging_state.episode_successes.at[wrapper_state.prev_milestone_idx].add(1),
            lambda: logging_state.episode_successes,
        )

        # DO NOT update total successes here. Accumulated in reset only.
        new_milestone_successes = logging_state.milestone_successes

        # Track Craftax achievements and score on episode completion
        total_achievements_completed = logging_state.total_achievements_completed
        total_craftax_score = logging_state.total_craftax_score

        # Compute achievement additions dynamically at every frame using differences
        pad_size = NUM_CRAFTAX_ACHIEVEMENTS - env_state.achievements.shape[-1]
        if pad_size > 0:
            curr_ach = jnp.pad(env_state.achievements, (0, pad_size))
            prev_ach = jnp.pad(prev_env_state.achievements, (0, pad_size))
        else:
            curr_ach = env_state.achievements
            prev_ach = prev_env_state.achievements

        ach_diffs = jnp.maximum(0, curr_ach.astype(jnp.int32) - prev_ach.astype(jnp.int32))

        step_ach_count = jnp.sum(ach_diffs)
        step_score = jnp.sum(ach_diffs.astype(jnp.float32) * ACHIEVEMENT_REWARD_MAP)

        total_achievements_completed = total_achievements_completed + step_ach_count
        total_craftax_score = total_craftax_score + step_score

        new_achievement_counts = logging_state.achievement_counts + ach_diffs

        new_logging_state = LoggingState(
            episodes=logging_state.episodes,
            milestone_successes=new_milestone_successes,
            episode_successes=new_episode_successes,
            is_started=logging_state.is_started,
            total_achievements_completed=total_achievements_completed,
            total_craftax_score=total_craftax_score,
            achievement_counts=new_achievement_counts,
        )

        return obs, env_state, reward, done, info, wrapper_state, new_logging_state


class BenchmarkingAutoResetWrapper:
    def __init__(self, logging_env):
        self.logging_env = logging_env
        
    
    def reset(self, key, env_params, logging_state):
        return self.logging_env.reset(key, env_params, logging_state)
    
    def step(self, key, env_state, action, env_params, wrapper_state, logging_state):
        obs_st, env_state_st, reward, done, info, wrapper_state_st, logging_state_st = self.logging_env.step(
            env_state, action, env_params, wrapper_state, logging_state
        )

        done_bool = jnp.asarray(done).astype(bool)

        key, subkey = jax.random.split(key)
        obs_re, env_state_re, wrapper_state_re, logging_state_re = self.logging_env.reset(subkey, env_params, logging_state_st)
    
        obs = jax.tree.map(lambda r, s: jax.lax.select(done_bool, r, s), obs_re, obs_st)
        env_state = jax.tree.map(lambda r, s: jax.lax.select(done_bool, r, s), env_state_re, env_state_st)
        wrapper_state = jax.tree.map(lambda r, s: jax.lax.select(done_bool, r, s), wrapper_state_re, wrapper_state_st)
        logging_state = jax.tree.map(lambda r, s: jax.lax.select(done_bool, r, s), logging_state_re, logging_state_st)

        return obs, env_state, reward, done, info, wrapper_state, logging_state


class BenchmarkingBatchingWrapper:
    def __init__(self, auto_reset_env, num_envs):
        self.auto_reset_env = auto_reset_env
        self.num_envs = num_envs
        self.num_milestones = auto_reset_env.logging_env.num_milestones

        self._v_reset = jax.vmap(self.auto_reset_env.reset, in_axes=(0, None, 0))
        self._v_step = jax.vmap(self.auto_reset_env.step, in_axes=(0, 0, 0, None, 0, 0))

    def make_initial_logging_states(self):
        episodes = jnp.zeros((self.num_envs), dtype=jnp.int32)
        milestone_successes = jnp.zeros((self.num_envs, self.num_milestones), dtype=jnp.int32)
        episode_successes = jnp.zeros((self.num_envs, self.num_milestones), dtype=jnp.int32)
        is_started = jnp.zeros((self.num_envs), dtype=jnp.bool_)
        total_achievements_completed = jnp.zeros((self.num_envs,), dtype=jnp.int32)
        total_craftax_score = jnp.zeros((self.num_envs,), dtype=jnp.float32)
        achievement_counts = jnp.zeros((self.num_envs, NUM_CRAFTAX_ACHIEVEMENTS), dtype=jnp.int32)

        init_logging_state = LoggingState(
            episodes=episodes,
            milestone_successes=milestone_successes,
            episode_successes=episode_successes,
            is_started=is_started,
            total_achievements_completed=total_achievements_completed,
            total_craftax_score=total_craftax_score,
            achievement_counts=achievement_counts,
        )

        return init_logging_state

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, rng, env_params, logging_states=None):
        if logging_states is None:
            logging_states = self.make_initial_logging_states()
        rng, _rng = jax.random.split(rng)
        rngs = jax.random.split(_rng, self.num_envs)
        obs, env_states, wrapper_states, logging_states = self._v_reset(rngs, env_params, logging_states)
        return obs, env_states, wrapper_states, logging_states
    
    @partial(jax.jit, static_argnums=(0,))
    def step(self, rng, env_states, actions, env_params, wrapper_states, logging_states):
        rng, _rng = jax.random.split(rng)
        rngs = jax.random.split(_rng, self.num_envs)
        obs, env_states, reward, done, info, wrapper_states, logging_states = self._v_step(rngs, env_states, actions, env_params, wrapper_states, logging_states)
        return obs, env_states, reward, done, info, wrapper_states, logging_states


class CraftingBenchmarkWrapper(BaseBenchmarkWrapper):
    
    def __init__(self, base_env, base_skills_dict, elite_skills_dict=None, max_eval_steps=4000):
        super().__init__(
            base_env=base_env,
            base_skills_dict=base_skills_dict,
            elite_skills_dict=elite_skills_dict,
            max_eval_steps=max_eval_steps,
        )

        self.milestone_conditions = [
            self._milestone_1,
            self._milestone_2,
            self._milestone_3,
            self._milestone_4,
            self._milestone_5,

        ]

        self.high_level_goals = [
            "craft_iron_pickaxe",
            "craft_iron_sword",
            "craft_iron_armour"
        ]

        self.milestone_names = [
            "craft_wood_pickaxe",
            "craft_stone_pickaxe",
            "craft_iron_pickaxe",
            "craft_iron_sword",
            "craft_iron_armour"]

        
    
    def _milestone_1(self, env_state):
        return env_state.inventory.pickaxe == 1
    
    def _milestone_2(self, env_state):
        return env_state.inventory.pickaxe == 2 
    
    def _milestone_3(self, env_state):
        return env_state.inventory.pickaxe == 3
    
    def _milestone_4(self, env_state):
        return env_state.inventory.sword == 3
        
    def _milestone_5(self, env_state):
        return jnp.greater_equal(env_state.inventory.armour.sum(), 1)


class NavigationBenchmarkWrapper(BaseBenchmarkWrapper):
    def __init__(self, base_env, base_skills_dict, elite_skills_dict=None, max_eval_steps=4000):
        super().__init__(
            base_env=base_env,
            base_skills_dict=base_skills_dict,
            elite_skills_dict=elite_skills_dict,
            max_eval_steps=max_eval_steps,
        )
        

        self.high_level_goals = [
            "descend_to_dungeon",
            "kill_8_dungeon_monsters",
            "descend_to_gnomish_mines",
            "kill_8_gnomish_mines_monsters",
            "descend_to_sewers",
            "find_enchantment_table"
        ]   

        self.milestone_conditions = [
            self._milestone_1,
            self._milestone_2,
            self._milestone_3,
            self._milestone_4,
            self._milestone_5,
            self._milestone_6,
        ]

        self.milestone_names = [
            "descend_to_dungeon",
            "kill_8_dungeon_monsters",
            "descend_to_gnomish_mines",
            "kill_8_gnomish_mines_monsters",
            "descend_to_sewers",
            "find_enchantment_table"
        ]


    
    def _milestone_1(self, env_state):
        return env_state.player_level == 1
    
    def _milestone_2(self, env_state):
        return env_state.monsters_killed[1] >= 8
    
    def _milestone_3(self, env_state):
        return env_state.player_level == 2
    
    def _milestone_4(self, env_state):
        return env_state.monsters_killed[2] >= 8
    
    def _milestone_5(self, env_state):
        return env_state.player_level == 3
    
    def _milestone_6(self, env_state):
        return jnp.logical_or(exists_stationary_object(env_state, BlockType.ENCHANTMENT_TABLE_ICE.value), exists_stationary_object(env_state, BlockType.ENCHANTMENT_TABLE_FIRE.value))


class CompositeBenchmarkWrapper(BaseBenchmarkWrapper):
    def __init__(self, base_env, base_skills_dict, elite_skills_dict=None, max_eval_steps=4000):
        super().__init__(
            base_env=base_env,
            base_skills_dict=base_skills_dict,
            elite_skills_dict=elite_skills_dict,
            max_eval_steps=max_eval_steps,
        )

        self.milestone_conditions = [
            self._milestone_1,
            self._milestone_2,
            self._milestone_3,
            self._milestone_4,
            self._milestone_5,
            self._milestone_6,
            self._milestone_7,
            self._milestone_8,
            self._milestone_9,
            self._milestone_10,
            self._milestone_11,
        ]


        self.milestone_names = [
            "craft_wood_pickaxe",
            "craft_stone_pickaxe",
            "craft_stone_sword",
            "craft_torches",
            "craft_arrows",
            "collect_sapling",
            "descend_to_dungeon",
            "find_potion",
            "kill_dungeon_mob",
            "ascend_to_overworld",
            "replenish_hunger",
        ]

    def _milestone_1(self, env_state):
        return env_state.inventory.pickaxe == 1
    
    def _milestone_2(self, env_state):
        return env_state.inventory.pickaxe == 2 
    
    def _milestone_3(self, env_state):
        return env_state.inventory.sword == 2
    
    def _milestone_4(self, env_state):
        return env_state.inventory.torches >= 1
    
    def _milestone_5(self, env_state):
        return env_state.inventory.arrows >= 1
    
    def _milestone_6(self, env_state):
        return env_state.inventory.sapling >= 1
    
    def _milestone_7(self, env_state):
        return env_state.player_level == 1
    
    def _milestone_8(self, env_state):
        return jnp.greater_equal(env_state.inventory.potions.sum(), 1)
    
    def _milestone_9(self, env_state):
        return env_state.monsters_killed[1] >= 2
    
    def _milestone_10(self, env_state):
        return env_state.player_level == 0
    
    def _milestone_11(self, env_state):
        return env_state.player_food >= 9


class MinesCompositeBenchmarkWrapper(BaseBenchmarkWrapper):
    def __init__(self, base_env, base_skills_dict, elite_skills_dict=None, max_eval_steps=4000):
        super().__init__(
            base_env=base_env,
            base_skills_dict=base_skills_dict,
            elite_skills_dict=elite_skills_dict,
            max_eval_steps=max_eval_steps,
        )

        self.milestone_conditions = [
            self._milestone_1,
            self._milestone_2,
            self._milestone_3,
            self._milestone_4,
            self._milestone_5,
            self._milestone_6,
            self._milestone_7,
            self._milestone_8,
            self._milestone_9,
            self._milestone_10,
        ]


        self.milestone_names = [
            "craft_wood_pickaxe",
            "craft_stone_pickaxe",
            "craft_torches",
            "descend_to_dungeon",
            "kill_8_dungeon_monsters",
            "descend_to_gnomish_mines",
            "place_torch",
            "kill_bat",
            "drink_water",
            "find_diamond"
        ]
    
    def _milestone_1(self, env_state):
        return env_state.inventory.pickaxe == 1
    
    def _milestone_2(self, env_state):
        return env_state.inventory.pickaxe == 2 
    
    def _milestone_3(self, env_state):
        return env_state.inventory.torches >= 1
    
    def _milestone_4(self, env_state):
        return env_state.player_level == 1
    
    def _milestone_5(self, env_state):
        return env_state.monsters_killed[1] >= 8
    
    def _milestone_6(self, env_state):
        return env_state.player_level == 2
    
    def _milestone_7(self, env_state):
        return jnp.logical_and(env_state.player_level == 2, exists_local_object(env_state, ItemType.TORCH.value, 1, True))
    
    def _milestone_8(self, env_state):
        return jnp.logical_and(env_state.player_level == 2, env_state.player_food >= 6)

    def _milestone_9(self, env_state):
        return jnp.logical_and(env_state.player_level == 2, env_state.player_drink >= 6)
    
    def _milestone_10(self, env_state):
        return jnp.logical_and(env_state.player_level == 2, exists_local_object(env_state, BlockType.DIAMOND.value, 3))


# Short benchmark name -> (wrapper class, key in benchmark_description_dict)
BENCHMARKS = {
    "crafting": (CraftingBenchmarkWrapper, "crafting_benchmark"),
    "navigation": (NavigationBenchmarkWrapper, "navigation_benchmark"),
    "composite": (CompositeBenchmarkWrapper, "composite_benchmark"),
    "mines_composite": (MinesCompositeBenchmarkWrapper, "mines_composite_benchmark"),
}
