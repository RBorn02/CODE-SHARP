"""Craftax (Extended): evaluate the generated policies on the policy-in-code benchmarks.

    python evaluate_extended.py --load_dir experiments/extended_run --gpus 0,1,2,3

For every benchmark with a policy file <load_dir>/policy_<Wrapper>_<iteration>.json
(written by generate_policies.py), each policy in it is evaluated in its own process
(codesharp/benchmark_eval.py) with seed = file seed + policy index, the benchmarks
spread over the given GPUs. Results go to policy_<Wrapper>_<iteration>_results.csv:
one row per policy, one column per milestone, each value the fraction of episodes
that reached that milestone with all earlier milestones completed.
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

# Evaluation order; benchmark i runs on GPU i % len(gpus). This script imports no JAX code,
# so it never touches a GPU itself.
BENCHMARKS = ["crafting", "navigation", "composite", "mines_composite"]


def evaluate_policy(args, policy_path, idx, seed, gpu):
    cmd = [sys.executable, "-m", "codesharp.benchmark_eval", "--config", args.config,
           "--load_dir", args.load_dir, "--policy_path", policy_path, "--policy_idx", idx,
           "--max_steps", str(args.max_steps), "--iteration", str(args.iteration),
           "--seed", str(seed), "--gpu", gpu]
    if args.model_dir:
        cmd += ["--model_dir", args.model_dir]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if line.startswith("__JSON_RESULT__:"):
            return json.loads(line.split(":", 1)[1])
    print(f"Policy {idx} of {os.path.basename(policy_path)} failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-3000:]}")
    return None


def main():
    parser = argparse.ArgumentParser(description="Evaluate generated policies on the Extended benchmarks.")
    parser.add_argument("--load_dir", required=True, help="run directory (archive, model/ and policy files)")
    parser.add_argument("--config", default="config/extended.yaml")
    parser.add_argument("--benchmark", default="all", choices=["all", *BENCHMARKS])
    parser.add_argument("--iteration", type=int, default=-1, help="archive iteration the policies were written for")
    parser.add_argument("--model_dir", default=None, help="agent checkpoint directory (default: <load_dir>/model, or model_latest if model has none)")
    parser.add_argument("--max_steps", type=int, default=2000)
    parser.add_argument("--gpus", default="0", help="comma-separated GPU ids; benchmarks are spread over them")
    parser.add_argument("--output_dir", default=None, help="where the results CSVs go (default: <load_dir>)")
    args = parser.parse_args()
    output_dir = args.output_dir or args.load_dir
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]

    # Policy files of this iteration, keyed by benchmark name ("crafting", ...)
    policy_files = {}
    for path in glob.glob(os.path.join(args.load_dir, f"policy_*BenchmarkWrapper_{args.iteration}.json")):
        with open(path) as f:
            policy_files[json.load(f)["benchmark_name"].removesuffix("_benchmark")] = path
    names = BENCHMARKS if args.benchmark == "all" else [args.benchmark]

    # One task per (benchmark, policy); all run in parallel, each benchmark on one GPU.
    jobs = []  # (benchmark, policy_path, [(idx, future)])
    with ThreadPoolExecutor(max_workers=64) as pool:
        for i, name in enumerate(names):
            if name not in policy_files:
                print(f"No policy file for {name} (iteration {args.iteration}) in {args.load_dir}")
                continue
            policy_path = policy_files[name]
            with open(policy_path) as f:
                policy_file = json.load(f)
            base_seed = int(policy_file.get("seed") or 0)
            gpu = gpus[i % len(gpus)]
            print(f"{name}: {len(policy_file['policies'])} policies on GPU {gpu}")
            futures = [(idx, pool.submit(evaluate_policy, args, policy_path, idx, base_seed + int(idx), gpu))
                       for idx in policy_file["policies"]]
            jobs.append((name, policy_path, futures))

        for name, policy_path, futures in jobs:
            results = [(idx, fut.result()) for idx, fut in futures]
            results = [(idx, r) for idx, r in results if r is not None]
            if not results:
                print(f"{name}: no successful evaluations")
                continue
            results.sort(key=lambda x: int(x[0]))
            milestones = list(results[0][1]["results"])
            out = os.path.join(output_dir, os.path.splitext(os.path.basename(policy_path))[0] + "_results.csv")
            with open(out, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["PolicyID", *milestones])
                for idx, r in results:
                    writer.writerow([r.get("policy_id", idx), *(f"{r['results'][m]['success_rate']:.4f}" for m in milestones)])
            print(f"{name}: results saved to {out}")


if __name__ == "__main__":
    main()
