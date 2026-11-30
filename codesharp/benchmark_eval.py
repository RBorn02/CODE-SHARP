"""Evaluates one LLM-written policy on its benchmark (run by evaluate_extended.py).

    python -m codesharp.benchmark_eval --config config/extended.yaml --load_dir RUN \
        --policy_path RUN/policy_CraftingBenchmarkWrapper_-1.json --policy_idx 0 --seed 0 --gpu 0

The policy is added to the run's skill archive as the goal skill, the trained
agent executes it in 256 parallel auto-resetting environments for --max_steps
steps, and the success rate of each milestone is printed as a line
`__JSON_RESULT__:{...}` that evaluate_extended.py collects.
"""
import os
import sys

# CUDA_VISIBLE_DEVICES must be set before JAX is imported.
_gpu = sys.argv[sys.argv.index("--gpu") + 1] if "--gpu" in sys.argv else "0"
os.environ["CUDA_VISIBLE_DEVICES"] = _gpu
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import argparse
import functools
import json

import jax
import jax.numpy as jnp
import yaml
from flax.training import checkpoints

from codesharp import benchmarks
from codesharp.agent import PPO_Transformer
from codesharp.archive import Archive
from codesharp.benchmarks import BenchmarkingLoggingWrapper, BenchmarkingAutoResetWrapper, BenchmarkingBatchingWrapper
from codesharp.envs import make_env
from codesharp.wrappers import make_craftax_global_logging_state

NUM_ENVS = 256


def main():
    parser = argparse.ArgumentParser(description="Evaluate one LLM-written policy on its benchmark.")
    parser.add_argument("--config", required=True, help="method config (config/extended.yaml)")
    parser.add_argument("--load_dir", required=True, help="run directory with the skill archive")
    parser.add_argument("--policy_path", required=True, help="policy file written by generate_policies.py")
    parser.add_argument("--policy_idx", required=True, help="which policy in the file to evaluate")
    parser.add_argument("--model_dir", default=None, help="agent checkpoint directory (default: <load_dir>/model, or model_latest if model has none)")
    parser.add_argument("--max_steps", type=int, default=2000)
    parser.add_argument("--iteration", type=int, default=-1, help="archive iteration to load (-1: last)")
    parser.add_argument("--seed", type=int, default=None, help="default: the seed stored in the policy file")
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    with open(args.policy_path) as f:
        policy_file = json.load(f)
    policy = policy_file["policies"][args.policy_idx]
    benchmark_name = policy_file["benchmark_name"]
    # Look the wrapper up by its class name, whatever module path the file records.
    BenchmarkWrapper = getattr(benchmarks, policy_file["benchmark_wrapper"].rsplit(".", 1)[-1])
    seed = args.seed if args.seed is not None else policy_file.get("seed")
    if seed is not None:
        config["seed"] = seed

    archive = Archive()
    archive.initialise()
    archive.load_archive(os.path.join(args.load_dir, "base_skill_repertoire_history.json"),
                         os.path.join(args.load_dir, "elite_skill_repertoire_history.json"),
                         iteration=args.iteration)

    # The policy class uses skill index 500 (set by generate_policies.py), the highest
    # index; the benchmark wrapper uses the highest-index skill as the target.
    base_skills_code = {**archive.base_skill_code_repertoire, policy["name"]: policy["code"]}
    base_env = make_env(config, auto_reset=True)
    env_params = base_env.default_params
    benchmark_env = BenchmarkWrapper(
        base_env=base_env,
        base_skills_dict=base_skills_code,
        elite_skills_dict=archive.elite_skill_code_repertoire,
        max_eval_steps=args.max_steps,
    )
    batch_env = BenchmarkingBatchingWrapper(
        BenchmarkingAutoResetWrapper(BenchmarkingLoggingWrapper(benchmark_env)), NUM_ENVS)

    config["num_envs"] = NUM_ENVS
    agent = PPO_Transformer(base_env.action_space(env_params).n, config)
    rng = jax.random.PRNGKey(config["seed"])
    rng, subkey = jax.random.split(rng)
    train_state = agent.init(subkey, NUM_ENVS, base_env, env_params, config["max_grad"],
                             config["learning_rate"], config["skill_embedding_dim"])

    # Restore the trained agent (orbax requires absolute paths)
    checkpoint_dir = args.model_dir or os.path.join(args.load_dir, "model")
    if args.model_dir is None and checkpoints.latest_checkpoint(os.path.abspath(checkpoint_dir)) is None:
        checkpoint_dir = os.path.join(args.load_dir, "model_latest")  # run stopped before its first save_steps checkpoint
    checkpoint_dir = os.path.abspath(checkpoint_dir)
    if checkpoints.latest_checkpoint(checkpoint_dir) is None:
        raise FileNotFoundError(f"No checkpoint found in {checkpoint_dir}")
    target = {"train_state": train_state, "skill_iteration": 0, "episode": 0,
              "logging_state": make_craftax_global_logging_state(num_skills=1)}
    train_state = checkpoints.restore_checkpoint(checkpoint_dir, target=target)["train_state"]

    # Environments auto-reset; milestone successes are accumulated over all episodes.
    logging_states = batch_env.make_initial_logging_states()
    rng, subkey = jax.random.split(rng)
    obs, env_state, wrapper_state, logging_states = batch_env.reset(subkey, env_params, logging_states)
    runner_state = (
        train_state, env_state, wrapper_state, logging_states,
        jnp.zeros((NUM_ENVS, config["window_mem"], config["num_layers"], config["embed_size"])),  # memories
        jnp.zeros((NUM_ENVS, config["num_heads"], 1, config["window_mem"] + 1), dtype=jnp.bool_),  # memory mask
        jnp.zeros((NUM_ENVS,), dtype=jnp.int32) + (config["window_mem"] + 1),  # memory mask index
        obs, jnp.zeros((NUM_ENVS,), dtype=bool), 0, subkey,
    )
    eval_step = jax.jit(functools.partial(agent.eval_step, env=batch_env, env_params=env_params))
    for _ in range(args.max_steps):
        runner_state, _ = eval_step(runner_state)

    final_logging_states = runner_state[3]
    successes = jnp.sum(final_logging_states.milestone_successes, axis=0)
    episodes = jnp.sum(final_logging_states.episodes)
    rates = successes / jnp.maximum(1, episodes)

    print(f"Policy {args.policy_idx} ({policy['name']}) on {benchmark_name}:")
    result = {"policy_id": args.policy_idx, "benchmark_name": benchmark_name, "results": {}}
    for i, name in enumerate(benchmark_env.milestone_names):
        print(f"  {name}: {rates[i] * 100:.2f}%")
        result["results"][name] = {"success_rate": float(rates[i]), "successes": int(successes[i]),
                                   "total_episodes": int(episodes)}
    print(f"__JSON_RESULT__:{json.dumps(result)}")


if __name__ == "__main__":
    main()
