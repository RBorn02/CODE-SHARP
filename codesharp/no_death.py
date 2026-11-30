"""Craftax (Extended) symbolic environment with player death disabled.

The Craftax-Extended experiments were run with the player's health pinned to
8.0 after every environment step (and at reset of the no-auto-reset env), so
the agent can never die. These subclasses reproduce exactly that change on top
of the stock `craftax==1.5.0` package; everything else is inherited unchanged.
Enabled with `no_death: true` in the config (see codesharp/envs.py).
"""
import jax
import jax.numpy as jnp
from jax import lax

from craftax.craftax.envs import craftax_symbolic_env as _cse

NO_DEATH_HEALTH = 8.0


def _no_death_step_env(env, rng, state, action, params):
    state, reward = _cse.craftax_step(rng, state, action, params, env.static_env_params)
    state = state.replace(player_health=jnp.float32(NO_DEATH_HEALTH))

    done = env.is_terminal(state, params)
    info = _cse.log_achievements_to_info(state, done)
    info["discount"] = env.discount(state, params)

    return (
        lax.stop_gradient(env.get_obs(state)),
        lax.stop_gradient(state),
        reward,
        done,
        info,
    )


class NoDeathCraftaxSymbolicEnvNoAutoReset(_cse.CraftaxSymbolicEnvNoAutoReset):
    """Used for training and skill evaluation (auto_reset=False)."""

    def step_env(self, rng, state, action, params):
        return _no_death_step_env(self, rng, state, action, params)

    def reset_env(self, rng, params):
        rng, _rng = jax.random.split(rng)
        state = _cse.generate_world(_rng, params, self.static_env_params)
        state = state.replace(player_health=jnp.float32(NO_DEATH_HEALTH))
        return self.get_obs(state), state


class NoDeathCraftaxSymbolicEnv(_cse.CraftaxSymbolicEnv):
    """Used for the policy-in-code benchmarks (auto_reset=True).

    Only `step_env` is changed: a freshly reset state keeps the default health
    until its first step, as in the original experiments.
    """

    def step_env(self, rng, state, action, params):
        return _no_death_step_env(self, rng, state, action, params)
