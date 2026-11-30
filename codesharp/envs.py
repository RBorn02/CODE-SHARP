"""Craftax environments: Classic vs Extended, and the env bundle used by the Trainer.

    variant = get_variant(config)                 # "classic" | "extended"
    env = make_env(config, auto_reset=False)      # Craftax env for that config
    bundle = get_env_bundle(config)               # env + wrappers + logging helpers

The variant also decides which Craftax modules are imported into the namespace
of the LLM-written skill code (see codesharp/skill_loader.py); it is passed on via
the CRAFTAX_VARIANT environment variable so worker processes see it too.
"""
import os
from typing import Literal

Variant = Literal["extended", "classic"]

_DEFAULT_VARIANT: Variant = "extended"
_DEFAULT_ENV_NAMES = {
    "extended": "Craftax-Symbolic-v1",
    "classic": "Craftax-Classic-Symbolic-v1",
}


def get_variant(config) -> Variant:
    """Read `craftax_variant` from a config dict. Defaults to 'extended'."""
    if config is None:
        return _DEFAULT_VARIANT
    v = str(config.get("craftax_variant", _DEFAULT_VARIANT)).lower()
    if v not in ("extended", "classic"):
        raise ValueError(f"Unknown craftax_variant: {v!r} (expected 'extended' or 'classic')")
    os.environ["CRAFTAX_VARIANT"] = v
    return v  # type: ignore[return-value]


def default_env_name(variant: Variant) -> str:
    return _DEFAULT_ENV_NAMES.get(variant, _DEFAULT_ENV_NAMES["extended"])


def make_env(config, auto_reset: bool):
    """Create the Craftax env described by `config` (env_name, craftax_variant, no_death)."""
    from craftax.craftax_env import make_craftax_env_from_name

    env_name = config.get("env_name", default_env_name(get_variant(config)))
    if config.get("no_death", False):
        if env_name != "Craftax-Symbolic-v1":
            raise ValueError("no_death is only implemented for Craftax-Symbolic-v1")
        from codesharp.no_death import NoDeathCraftaxSymbolicEnv, NoDeathCraftaxSymbolicEnvNoAutoReset
        return NoDeathCraftaxSymbolicEnv() if auto_reset else NoDeathCraftaxSymbolicEnvNoAutoReset()
    return make_craftax_env_from_name(env_name, auto_reset=auto_reset)


def detect_variant_from_env(base_env) -> Variant:
    """Infer the variant from the env's module path and export it as CRAFTAX_VARIANT,
    so that skill compilation imports the matching Craftax modules."""
    mod = type(base_env).__module__ or ""
    # Unwrap auto-reset / log wrappers until we find a craftax module
    cur = base_env
    seen = 0
    while "craftax" not in mod and hasattr(cur, "_env") and seen < 10:
        cur = cur._env
        mod = type(cur).__module__ or ""
        seen += 1
    v: Variant = "classic" if "craftax_classic" in mod else "extended"
    os.environ["CRAFTAX_VARIANT"] = v
    return v


def get_env_bundle(config: dict) -> dict:
    from codesharp.envs import get_variant, make_env
    from codesharp.resolver import SkillEnvWrapper
    from codesharp.wrappers import (
        SkillSuccessLogger, AutoResetSkillWrapper, BatchSkillEnvWrapper,
        make_craftax_global_logging_state,
        get_craftax_global_counters,
        create_craftax_synced_input_state,
        transfer_craftax_global_stats,
        compute_craftax_increments,
        aggregate_craftax_logging_state,
    )

    get_variant(config)  # sets CRAFTAX_VARIANT, which selects the Craftax modules for skill compilation

    def _make_env(cfg):
        # auto_reset=False: SkillEnvWrapper/AutoResetSkillWrapper own the reset and
        # need the true terminal env_state (see resolver.py _step_fn).
        env = make_env(cfg, auto_reset=False)
        return env, env.default_params

    return {
        "make_env": _make_env,
        "SkillEnvWrapper": SkillEnvWrapper,
        "SkillSuccessLogger": SkillSuccessLogger,
        "AutoResetSkillWrapper": AutoResetSkillWrapper,
        "BatchSkillEnvWrapper": BatchSkillEnvWrapper,
        "make_logging_state": make_craftax_global_logging_state,
        "get_global_counters": get_craftax_global_counters,
        "create_synced_input_state": create_craftax_synced_input_state,
        "transfer_global_stats": transfer_craftax_global_stats,
        "compute_increments": compute_craftax_increments,
        "aggregate_logging_state": aggregate_craftax_logging_state,
        "pytest_test_file": "tests/test_skill_template.py",
    }
