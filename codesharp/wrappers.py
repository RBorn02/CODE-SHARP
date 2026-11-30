"""Logging, auto-reset and batching wrappers around SkillEnvWrapper, plus Craftax achievement logging."""
import jax
import jax.numpy as jnp
import numpy as np

from typing import NamedTuple, Optional
from functools import partial

from craftax.craftax.constants import Achievement, ACHIEVEMENT_REWARD_MAP

NUM_CRAFTAX_ACHIEVEMENTS = len(Achievement)

# Index → name lookup for printing (indexed by enum value, not enum order)
_ACH_IDX_TO_NAME: dict = {a.value: a.name for a in Achievement}

class LoggingState(NamedTuple):
    """JIT-friendly state that keeps per-skill attempt and success counts,
    plus activation-tracking fields and sampled-skill raw counters.

    Fields:
      - attempts: int32 array [num_skills] -- number of times each skill was *activated*
      - successes: int32 array [num_skills] -- number of times each skill succeeded (reward==1) during an activation
      - prev_active: int32 scalar -- previously active skill branch index (or -1 if none)
      - success_recorded_for_active: int32 scalar 0/1 -- whether the current activation's success has been recorded
      - sampled_attempts: int32 array [num_skills] -- number of times each skill was *sampled* (at reset)
      - sampled_successes: int32 array [num_skills] -- number of times a sampled skill finished successfully
      - sampled_branch: int32 scalar -- branch index of the skill sampled at the most recent reset (or -1 if none)
      - env_rewards: int32 array [num_skills] -- number of environment reward events (info.env_reward==1) observed for each sampled skill
      - num_episodes_done: int32 scalar -- number of completed episodes
      - total_achievements_completed: int32 scalar -- sum of achievements completed across all episodes
      - total_craftax_score: float32 scalar -- sum of craftax scores across all episodes
      - per_achievement_counts: int32 array [NUM_CRAFTAX_ACHIEVEMENTS] -- per-episode count of each achievement obtained
    """
    attempts: jnp.ndarray
    successes: jnp.ndarray
    prev_active: jnp.ndarray
    success_recorded_for_active: jnp.ndarray
    sampled_attempts: jnp.ndarray
    sampled_successes: jnp.ndarray
    sampled_branch: jnp.ndarray
    env_rewards: jnp.ndarray
    num_dungeon_achieved: jnp.ndarray
    num_episodes_done: jnp.ndarray
    total_achievements_completed: jnp.ndarray
    total_craftax_score: jnp.ndarray
    per_achievement_counts: jnp.ndarray


# ---------------------------------------------------------------------------
# Module-level helpers used by the trainer (via codesharp/envs.py)
# ---------------------------------------------------------------------------

def make_craftax_global_logging_state(num_skills: int) -> "LoggingState":
    """Create an unbatched, zeroed LoggingState for global tracking."""
    return LoggingState(
        attempts=jnp.zeros((num_skills,), dtype=jnp.int32),
        successes=jnp.zeros((num_skills,), dtype=jnp.int32),
        sampled_attempts=jnp.zeros((num_skills,), dtype=jnp.int32),
        sampled_successes=jnp.zeros((num_skills,), dtype=jnp.int32),
        env_rewards=jnp.zeros((num_skills,), dtype=jnp.int32),
        num_dungeon_achieved=jnp.array(0, dtype=jnp.int32),
        num_episodes_done=jnp.array(0, dtype=jnp.int32),
        total_achievements_completed=jnp.array(0, dtype=jnp.int32),
        total_craftax_score=jnp.array(0.0, dtype=jnp.float32),
        per_achievement_counts=jnp.zeros((NUM_CRAFTAX_ACHIEVEMENTS,), dtype=jnp.int32),
        prev_active=jnp.array(-1, dtype=jnp.int32),
        success_recorded_for_active=jnp.array(0, dtype=jnp.int32),
        sampled_branch=jnp.array(-1, dtype=jnp.int32),
    )


def get_craftax_global_counters(logging_state: "LoggingState", num_envs: int) -> "LoggingState":
    """Extract global (unbatched) counters from a batched logging state."""
    return LoggingState(
        attempts=logging_state.attempts[0],
        successes=logging_state.successes[0],
        sampled_attempts=logging_state.sampled_attempts[0],
        sampled_successes=logging_state.sampled_successes[0],
        env_rewards=logging_state.env_rewards[0],
        num_dungeon_achieved=logging_state.num_dungeon_achieved[0],
        num_episodes_done=logging_state.num_episodes_done[0],
        total_achievements_completed=logging_state.total_achievements_completed[0],
        total_craftax_score=logging_state.total_craftax_score[0],
        per_achievement_counts=logging_state.per_achievement_counts[0],
        prev_active=jnp.array(-1, dtype=jnp.int32),
        success_recorded_for_active=jnp.array(0, dtype=jnp.int32),
        sampled_branch=jnp.array(-1, dtype=jnp.int32),
    )


def create_craftax_synced_input_state(
    global_counters: "LoggingState",
    per_env_trackers: "LoggingState",
    num_envs: int,
) -> "LoggingState":
    """Tile global counters and combine with per-env tracker fields."""
    return LoggingState(
        attempts=jnp.tile(global_counters.attempts[None, :], (num_envs, 1)),
        successes=jnp.tile(global_counters.successes[None, :], (num_envs, 1)),
        sampled_attempts=jnp.tile(global_counters.sampled_attempts[None, :], (num_envs, 1)),
        sampled_successes=jnp.tile(global_counters.sampled_successes[None, :], (num_envs, 1)),
        env_rewards=jnp.tile(global_counters.env_rewards[None, :], (num_envs, 1)),
        num_dungeon_achieved=jnp.tile(global_counters.num_dungeon_achieved[None], (num_envs,)),
        num_episodes_done=jnp.tile(global_counters.num_episodes_done[None], (num_envs,)),
        total_achievements_completed=jnp.tile(global_counters.total_achievements_completed[None], (num_envs,)),
        total_craftax_score=jnp.tile(global_counters.total_craftax_score[None], (num_envs,)),
        per_achievement_counts=jnp.tile(global_counters.per_achievement_counts[None, :], (num_envs, 1)),
        prev_active=per_env_trackers.prev_active,
        success_recorded_for_active=per_env_trackers.success_recorded_for_active,
        sampled_branch=per_env_trackers.sampled_branch,
    )


def transfer_craftax_global_stats(
    old_state: "LoggingState",
    new_state: "LoggingState",
    old_num_skills: int,
    new_num_skills: int,
) -> "LoggingState":
    """Copy per-skill stats from old state to new state when archive grows."""
    num_to_copy = min(old_num_skills, new_num_skills)

    def _copy(new_field, old_field):
        # Only do partial copy for per-skill arrays (shape matches num_skills).
        # Fixed-size arrays like per_achievement_counts carry over fully.
        if new_field.ndim == 1 and new_field.shape[0] == new_num_skills:
            return new_field.at[:num_to_copy].set(old_field[:num_to_copy])
        return old_field

    return jax.tree.map(_copy, new_state, old_state)


def compute_craftax_increments(
    output: "LoggingState",
    input_state: "LoggingState",
) -> "LoggingState":
    """Compute per-env increments (output - input) for all counter fields."""
    return LoggingState(
        attempts=output.attempts - input_state.attempts,
        successes=output.successes - input_state.successes,
        sampled_attempts=output.sampled_attempts - input_state.sampled_attempts,
        sampled_successes=output.sampled_successes - input_state.sampled_successes,
        env_rewards=output.env_rewards - input_state.env_rewards,
        num_dungeon_achieved=output.num_dungeon_achieved - input_state.num_dungeon_achieved,
        num_episodes_done=output.num_episodes_done - input_state.num_episodes_done,
        total_achievements_completed=output.total_achievements_completed - input_state.total_achievements_completed,
        total_craftax_score=output.total_craftax_score - input_state.total_craftax_score,
        per_achievement_counts=output.per_achievement_counts - input_state.per_achievement_counts,
        # Tracker fields are not incremental — carry output values through
        prev_active=output.prev_active,
        success_recorded_for_active=output.success_recorded_for_active,
        sampled_branch=output.sampled_branch,
    )


def aggregate_craftax_logging_state(per_env: "LoggingState") -> "LoggingState":
    """Sum per-env increments into a single global increment."""
    return LoggingState(
        attempts=jnp.sum(per_env.attempts, axis=0).astype(jnp.int32),
        successes=jnp.sum(per_env.successes, axis=0).astype(jnp.int32),
        sampled_attempts=jnp.sum(per_env.sampled_attempts, axis=0).astype(jnp.int32),
        sampled_successes=jnp.sum(per_env.sampled_successes, axis=0).astype(jnp.int32),
        env_rewards=jnp.sum(per_env.env_rewards, axis=0).astype(jnp.int32),
        num_dungeon_achieved=jnp.sum(per_env.num_dungeon_achieved).astype(jnp.int32),
        num_episodes_done=jnp.sum(per_env.num_episodes_done).astype(jnp.int32),
        total_achievements_completed=jnp.sum(per_env.total_achievements_completed).astype(jnp.int32),
        total_craftax_score=jnp.sum(per_env.total_craftax_score),
        per_achievement_counts=jnp.sum(per_env.per_achievement_counts, axis=0).astype(jnp.int32),
        prev_active=jnp.array(-1, dtype=jnp.int32),
        success_recorded_for_active=jnp.array(0, dtype=jnp.int32),
        sampled_branch=jnp.array(-1, dtype=jnp.int32),
    )


class SkillSuccessLogger:
    def __init__(self, skill_env_wrapper):
        self.skill_wrapper = skill_env_wrapper
        self.base_env = skill_env_wrapper.base_env
        self.num_skills = int(self.skill_wrapper.num_skills)

        self._reset_jitted = jax.jit(self._reset_fn, static_argnums=(2,))
        self._step_jitted = jax.jit(self._step_fn, static_argnums=(5,))

    def reset(self, key, env_params, logging_state):
        return self._reset_jitted(key, env_params, self.skill_wrapper, logging_state)

    def step(self, env_state, action, env_params, wrapper_state, logging_state):
        return self._step_jitted(env_state, action, env_params, wrapper_state, logging_state, self.skill_wrapper)

    def _reset_fn(self, key, env_params, skill_wrapper, logging_state):
        # The core wrapper now samples internally and returns the full state
        obs, env_state, wrapper_state = skill_wrapper.reset(key, env_params, logging_state)

        attempts = logging_state.attempts
        successes = logging_state.successes
        sampled_attempts = logging_state.sampled_attempts
        sampled_successes = logging_state.sampled_successes
        env_rewards = logging_state.env_rewards
        num_dungeon_achieved = logging_state.num_dungeon_achieved

        active_skill = jnp.asarray(wrapper_state.active_skill_idx).astype(jnp.int32)
        attempts = attempts.at[active_skill].add(1)

        # The sampled (goal) skill comes from the new wrapper_state
        sampled_branch = jnp.asarray(wrapper_state.sampled_skill_idx).astype(jnp.int32)

        prev_active = active_skill
        success_recorded_for_active = jnp.array(0, dtype=jnp.int32)

        new_logging_state = LoggingState(
            attempts=attempts,
            successes=successes,
            prev_active=prev_active,
            success_recorded_for_active=success_recorded_for_active,
            sampled_attempts=sampled_attempts,
            sampled_successes=sampled_successes,
            sampled_branch=sampled_branch,
            env_rewards=env_rewards,
            num_dungeon_achieved=num_dungeon_achieved,
            num_episodes_done=logging_state.num_episodes_done,
            total_achievements_completed=logging_state.total_achievements_completed,
            total_craftax_score=logging_state.total_craftax_score,
            per_achievement_counts=logging_state.per_achievement_counts,
        )
        return obs, env_state, wrapper_state, new_logging_state

    def _step_fn(self, env_state, action, env_params, wrapper_state, logging_state, skill_wrapper):
        prev_state = env_state
        
        obs, env_state, reward, sampled_skill_completed, episode_done, info, wrapper_state = skill_wrapper.step(
            env_state, action, env_params, wrapper_state, logging_state
        )
        
        active_skill = jnp.asarray(wrapper_state.active_skill_idx).astype(jnp.int32)
        is_new_activation = active_skill != logging_state.prev_active

        attempts = logging_state.attempts
        successes = logging_state.successes
        sampled_attempts = logging_state.sampled_attempts
        sampled_successes = logging_state.sampled_successes
        new_sampled_branch = wrapper_state.sampled_skill_idx
        env_rewards = logging_state.env_rewards
        num_dungeon_achieved = logging_state.num_dungeon_achieved

        env_reward_obtained = (reward > 0)
        env_rewards = jax.lax.cond(
            env_reward_obtained, 
            lambda r: r.at[logging_state.sampled_branch].add(1), 
            lambda r: r, 
            env_rewards
        )

        attempts = jax.lax.cond(
            is_new_activation, 
            lambda a: a.at[active_skill].add(1), 
            lambda a: a, 
            attempts
        )
        
        # Count attempt if skill succeeded, OR terminated (timeout), OR episode ended
        should_log_attempt = jnp.logical_or(sampled_skill_completed, info.skill_terminated)
        should_log_attempt = jnp.logical_or(should_log_attempt, episode_done)

        sampled_attempts = jax.lax.cond(
            should_log_attempt,
            lambda a: a.at[logging_state.sampled_branch].add(1), 
            lambda a: a, 
            sampled_attempts
        )

        sampled_successes = jax.lax.cond(
            jnp.logical_and(sampled_skill_completed, reward >= 1),
            lambda s: s.at[logging_state.sampled_branch].add(1), 
            lambda s: s, 
            sampled_successes
        )

        success_recorded = jax.lax.select(is_new_activation, jnp.array(0, dtype=jnp.int32), logging_state.success_recorded_for_active)
        reward_is_one = (reward >= 1)
        should_record_success = jnp.logical_and(reward_is_one, (success_recorded == 0))

        successes = jax.lax.cond(
            should_record_success, 
            lambda s: s.at[logging_state.prev_active].add(1), 
            lambda s: s, 
            successes
        )

        success_recorded = jax.lax.select(should_record_success, jnp.array(1, dtype=jnp.int32), success_recorded)

        prev_active = active_skill

        if env_state.achievements.shape[0] > 30:
            dungeon_achieved = jnp.logical_and(env_state.achievements[30], jnp.logical_not(prev_state.achievements[30]))
        else:
            dungeon_achieved = jnp.array(False, dtype=bool)
            
        num_dungeon_achieved = jax.lax.cond(
            dungeon_achieved, lambda d: num_dungeon_achieved + 1,
            lambda d: num_dungeon_achieved,
            dungeon_achieved)

        # Track per-episode Craftax achievements and score on episode completion.
        # Use info.env_done (raw Craftax done: player death / step limit) so that
        # premature episode endings caused by no_skills_left do NOT inflate the
        # denominator and skew achievement success rates downward.
        craftax_done = info.env_done
        num_episodes_done = logging_state.num_episodes_done
        total_achievements_completed = logging_state.total_achievements_completed
        total_craftax_score = logging_state.total_craftax_score
        per_achievement_counts = logging_state.per_achievement_counts

        episode_ach_count = jnp.sum(env_state.achievements.astype(jnp.int32))
        n_ach = env_state.achievements.shape[0]
        _reward_map = ACHIEVEMENT_REWARD_MAP[:n_ach]
        episode_score = jnp.sum(env_state.achievements.astype(jnp.float32) * _reward_map)

        num_episodes_done = jax.lax.cond(
            craftax_done, lambda _: num_episodes_done + 1, lambda _: num_episodes_done, None)
        total_achievements_completed = jax.lax.cond(
            craftax_done, lambda _: total_achievements_completed + episode_ach_count, lambda _: total_achievements_completed, None)
        total_craftax_score = jax.lax.cond(
            craftax_done,
            lambda _: total_craftax_score.astype(jnp.float32) + episode_score.astype(jnp.float32),
            lambda _: total_craftax_score.astype(jnp.float32),
            None)
        # Increment per-achievement counts only on full Craftax episode completions
        per_achievement_counts = jax.lax.cond(
            craftax_done,
            lambda p: p.at[:n_ach].add(env_state.achievements.astype(jnp.int32)),
            lambda p: p,
            per_achievement_counts,
        )

        new_logging_state = LoggingState(
            attempts=attempts,
            successes=successes,
            prev_active=prev_active,
            success_recorded_for_active=success_recorded,
            sampled_attempts=sampled_attempts,
            sampled_successes=sampled_successes,
            sampled_branch=new_sampled_branch,
            env_rewards=env_rewards,
            num_dungeon_achieved=num_dungeon_achieved,
            num_episodes_done=num_episodes_done,
            total_achievements_completed=total_achievements_completed,
            total_craftax_score=total_craftax_score,
            per_achievement_counts=per_achievement_counts,
        )

        return obs, env_state, reward, episode_done, info, wrapper_state, new_logging_state


def print_craftax_achievement_rates(logging_state: LoggingState) -> None:
    """Print per-achievement success rates from an unbatched global LoggingState.

    Shows the fraction of completed episodes in which each Craftax achievement
    was obtained at least once, sorted by success rate descending.
    """
    num_eps = int(jax.device_get(logging_state.num_episodes_done))
    if num_eps == 0:
        print("  [No episodes completed yet — achievement rates unavailable]")
        return

    counts = np.asarray(jax.device_get(logging_state.per_achievement_counts))
    n_ach = len(counts)

    rows = []
    for idx in range(n_ach):
        name = _ACH_IDX_TO_NAME.get(idx)
        if name is None:
            continue  # sparse enum: index not a valid achievement
        count = int(counts[idx])
        rate = count / num_eps
        rows.append((rate, name, count))

    rows.sort(key=lambda r: r[0], reverse=True)

    print(f"\n{'Achievement':<32} {'Rate':>7}  {'Count':>7} / {num_eps} eps")
    print("-" * 60)
    for rate, name, count in rows:
        marker = "*" if count > 0 else " "
        print(f"{marker} {name:<30} {rate:>7.3f}  {count:>7}")
    print("-" * 60)


class BatchSkillEnvWrapper:
    def __init__(self, env, num_envs: int):
        self.env = env
        self.base_env = self.env.base_env
        self.skill_wrapper = env.skill_wrapper
        self.num_envs = int(num_envs)
        self.num_skills = int(self.env.num_skills)
        # vmap signature for reset: (key, env_params, logging_state)
        self._v_reset = jax.vmap(self.env.reset, in_axes=(0, None, 0))
        # vmap signature for step: (key, env_state, action, env_params, wrapper_state, logging_state)
        self._v_step = jax.vmap(self.env.step, in_axes=(0, 0, 0, None, 0, 0))

    def make_initial_logging_states(self) -> LoggingState:
        attempts = jnp.zeros((self.num_envs, self.num_skills), dtype=jnp.int32)
        successes = jnp.zeros((self.num_envs, self.num_skills), dtype=jnp.int32)
        env_rewards = jnp.zeros((self.num_envs, self.num_skills), dtype=jnp.int32)
        sampled_attempts = jnp.zeros((self.num_envs, self.num_skills), dtype=jnp.int32)
        sampled_successes = jnp.zeros((self.num_envs, self.num_skills), dtype=jnp.int32)
        prev_active = jnp.full((self.num_envs,), -1, dtype=jnp.int32)
        sampled_branch = jnp.full((self.num_envs,), -1, dtype=jnp.int32)
        success_recorded_for_active = jnp.zeros((self.num_envs,), dtype=jnp.int32)
        num_dungeon_achieved = jnp.zeros((self.num_envs,), dtype=jnp.int32)
        num_episodes_done = jnp.zeros((self.num_envs,), dtype=jnp.int32)
        total_achievements_completed = jnp.zeros((self.num_envs,), dtype=jnp.int32)
        total_craftax_score = jnp.zeros((self.num_envs,), dtype=jnp.float32)
        per_achievement_counts = jnp.zeros((self.num_envs, NUM_CRAFTAX_ACHIEVEMENTS), dtype=jnp.int32)
        return LoggingState(attempts=attempts, successes=successes, prev_active=prev_active, success_recorded_for_active=success_recorded_for_active,
                            sampled_attempts=sampled_attempts, sampled_successes=sampled_successes, sampled_branch=sampled_branch,
                            env_rewards=env_rewards, num_dungeon_achieved=num_dungeon_achieved,
                            num_episodes_done=num_episodes_done, total_achievements_completed=total_achievements_completed,
                            total_craftax_score=total_craftax_score, per_achievement_counts=per_achievement_counts)

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, rng: jax.random.PRNGKey, env_params, logging_states: Optional[LoggingState] = None):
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


class AutoResetSkillWrapper:
    def __init__(self, env):
        self.env = env
        self.num_skills = self.env.num_skills
        self.base_env = self.env.base_env
        self.skill_wrapper = env.skill_wrapper

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, rng: jax.random.PRNGKey, env_params, logging_states: Optional[LoggingState] = None):
        return self.env.reset(rng, env_params, logging_states)

    @partial(jax.jit, static_argnums=(0,))
    def step(self, rng: jax.random.PRNGKey, env_states, actions, env_params, wrapper_states, logging_states):
        obs_st, env_state_st, reward, done, info, wrapper_state_st, logging_state_st = self.env.step(
            env_states, actions, env_params, wrapper_states, logging_states
        )
        
        done_bool = jnp.asarray(done).astype(bool)
        
        # Now correctly calls the new reset function with the latest logging state
        # The environment will sample its own skill internally.
        rng, _rng = jax.random.split(rng)
        obs_re, env_state_re, wrapper_state_re, logging_state_re = self.env.reset(
            _rng, env_params, logging_state_st
        )
        
        obs = jax.tree.map(lambda r, s: jax.lax.select(done_bool, r, s), obs_re, obs_st)
        env_state = jax.tree.map(lambda r, s: jax.lax.select(done_bool, r, s), env_state_re, env_state_st)
        wrapper_state = jax.tree.map(lambda r, s: jax.lax.select(done_bool, r, s), wrapper_state_re, wrapper_state_st)
        logging_state = jax.tree.map(lambda r, s: jax.lax.select(done_bool, r, s), logging_state_re, logging_state_st)
        
        return obs, env_state, reward, done, info, wrapper_state, logging_state

