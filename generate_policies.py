"""Craftax (Extended): the LLM writes a policy-in-code for each benchmark task.

    python generate_policies.py --user_config config/user.yaml --load_dir experiments/extended_run

The LLM composes the skills of the run's archive into a high-level policy class
(`BenchmarkSolver`) for each benchmark. Policies are stored in
<load_dir>/policy_<Wrapper>_<iteration>.json and evaluated with evaluate_extended.py.
Existing valid policies in that file are kept; only the missing ones are generated.
"""
import os
# Policy generation only queries the LLM; keep JAX (imported via the benchmarks) off the GPU.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import ast
import json
from string import Template

from openai import OpenAI

from codesharp.archive import Archive
from codesharp.benchmarks import BENCHMARKS, benchmark_description_dict
from codesharp.config import load_config
from codesharp.parsing import extract_skill_functions

POLICY_SKILL_INDEX = 500  # above every archive index; the benchmark wrapper targets the highest index


def load_valid_policies(policy_path):
    """Policies already in the file whose code defines the named class."""
    if not os.path.exists(policy_path):
        return {}
    with open(policy_path) as f:
        policies = json.load(f).get("policies", {})
    valid = {}
    for k, v in policies.items():
        try:
            names = {n.name for n in ast.walk(ast.parse(v.get("code", ""))) if isinstance(n, ast.ClassDef)}
        except SyntaxError:
            names = set()
        if v.get("name") in names:
            valid[k] = v
        else:
            print(f"Discarding invalid policy {k} in {policy_path}")
    return valid


def generate(name, args, config, client, archive, env_description, prompt_template):
    wrapper, description_key = BENCHMARKS[name]
    policy_path = os.path.join(args.load_dir, f"policy_{wrapper.__name__}_{args.iteration}.json")
    policies = load_valid_policies(policy_path)
    num_needed = args.num_generations - len(policies)
    if num_needed <= 0:
        print(f"{name}: already has {len(policies)} policies in {policy_path}")
        return

    prompt = prompt_template.substitute(
        environment_description=env_description,
        milestones="\n".join(f"- {m}" for m in benchmark_description_dict[description_key]),
        skill_repertoire=archive.base_skill_code_repertoire,
        next_skill_index=POLICY_SKILL_INDEX,
        success_rates=archive.skill_performance,
    )
    print(f"{name}: generating {num_needed} policies...")
    try:
        response = client.completions.create(model=config["code_model"], prompt=[prompt] * num_needed,
                                             max_tokens=20000, temperature=0.6, top_p=0.95)
    except Exception as e:
        print(f"{name}: generation failed: {e}")
        return

    next_idx = max((int(k) for k in policies if k.isdigit()), default=-1) + 1
    added = 0
    for choice in response.choices:
        extracted = extract_skill_functions(choice.text)
        if not extracted:
            print(f"{name}: could not extract a policy class from generation {choice.index}")
            continue
        policy_name, policy_code = next(iter(extracted.items()))
        print(policy_code)
        policies[str(next_idx + added)] = {"code": policy_code, "name": policy_name}
        added += 1
    if not added:
        print(f"{name}: no new policies were generated")
        return

    with open(policy_path, "w") as f:
        json.dump({"benchmark_wrapper": f"codesharp.benchmarks.{wrapper.__name__}",
                   "benchmark_name": description_key, "seed": config["seed"], "policies": policies}, f, indent=4)
    print(f"{name}: saved {len(policies)} policies to {policy_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate policies-in-code for the Extended benchmarks.")
    parser.add_argument("--user_config", required=True, help="user config with the LLM endpoint and code_model")
    parser.add_argument("--load_dir", required=True, help="run directory with the skill archive")
    parser.add_argument("--config", default="config/extended.yaml")
    parser.add_argument("--benchmark", default="all", choices=["all", *BENCHMARKS])
    parser.add_argument("--num_generations", type=int, default=3, help="policies per benchmark")
    parser.add_argument("--iteration", type=int, default=-1, help="archive iteration to compose (-1: last)")
    parser.add_argument("--seed", type=int, default=None, help="evaluation seed stored with the policies")
    args = parser.parse_args()

    config = load_config(args.config, args.user_config)
    if args.seed is not None:
        config["seed"] = args.seed
    client = OpenAI(base_url=config.get("openai_base_url"), api_key=config.get("openai_api_key"),
                    timeout=config.get("openai_timeout", 3600.0))

    archive = Archive()
    archive.initialise()
    archive.load_archive(os.path.join(args.load_dir, "base_skill_repertoire_history.json"),
                         os.path.join(args.load_dir, "elite_skill_repertoire_history.json"),
                         iteration=args.iteration)
    with open("prompts/benchmark_solve_prompt.txt") as f:
        prompt_template = Template(f.read())
    # Same environment description the skills were discovered with
    with open(os.path.join(config["prompts_folder"], config["prompt_environment_description"])) as f:
        env_description = f.read()

    for name in (BENCHMARKS if args.benchmark == "all" else [args.benchmark]):
        generate(name, args, config, client, archive, env_description, prompt_template)


if __name__ == "__main__":
    main()
