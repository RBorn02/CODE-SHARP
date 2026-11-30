# CODE-SHARP

**Continuous Open-ended Discovery and Evolution of Skills as Hierarchical Reward Programs** (NeurIPS 2026)

[Project page](https://rborn02.github.io/CODE-SHARP/) · [Paper](https://arxiv.org/abs/2602.10085)

A foundation model (FM) proposes skills as executable reward programs, and a
single goal-conditioned agent learns to solve them. The skill archive grows and
evolves over time. This repository runs CODE-SHARP on **Craftax-Classic** and
**Craftax (Extended)**.

## Setup

```bash
conda create -n code-sharp python=3.10 -y && conda activate code-sharp
pip install -r requirements.txt
cp config/user.example.yaml config/user.yaml   # then edit it
```

`config/user.yaml` holds your machine-specific settings: the FM endpoint and
model names, the GPU, and Weights & Biases (set `wandb_mode: "disabled"` to run
without an account).

**FM server.** The code calls an OpenAI-compatible `/v1/completions` endpoint,
e.g. [vLLM](https://github.com/vllm-project/vllm):

```bash
vllm serve Qwen/Qwen3.5-27B --max-model-len 131072
```

Use a model of this size: small models (e.g. Qwen3.5-4B) do not produce usable
proposals. Run the server on a different GPU from the agent training. The prompts
use the Qwen chat format (see `codesharp/sampler.py` to change it).

## Training

```bash
scripts/train_classic.sh config/user.yaml     # Craftax-Classic
scripts/train_extended.sh config/user.yaml    # Craftax (Extended)
```

Runs are saved to `experiments/<run_name>/` (skill archive and agent checkpoints).
To resume a run, add `restart_from_checkpoint: True` to your user config and
start the same script again. Craftax (Extended) is run without player death
(`no_death: True` in `config/extended.yaml`).

## Evaluation

**Craftax-Classic**: success rate on each of the 22 achievements, using the
skill that best matches the achievement as the goal.

```bash
python evaluate_classic.py --load_dir experiments/classic_run
```

**Craftax (Extended)**: the FM writes a policy that composes the discovered
skills for each of four long-horizon benchmarks (crafting, navigation, composite,
mines composite), and the agent executes it.

```bash
python generate_policies.py --user_config config/user.yaml --load_dir experiments/extended_run
python evaluate_extended.py --load_dir experiments/extended_run --gpus 0,1,2,3
```

Results are written as CSV files to the run directory.

## Code layout

```
train.py                skill discovery + agent training
evaluate_classic.py     Craftax-Classic evaluation
generate_policies.py    Craftax (Extended): FM writes benchmark policies
evaluate_extended.py    Craftax (Extended): evaluate those policies
codesharp/              the library (archive, FM sampler, trainer, agent, envs, benchmarks)
tests/                  unit tests every proposed skill must pass
config/  prompts/  scripts/  docs/ (project page)
```

## License

MIT, see `LICENSE`. The Transformer-XL in `codesharp/transformer_xl/` is adapted
from [Reytuag/transformerXL_PPO_JAX](https://github.com/Reytuag/transformerXL_PPO_JAX)
(MIT). The environments are from [Craftax](https://github.com/MichaelTMatthews/Craftax).
