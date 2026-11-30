"""
Craftax-Classic: per-achievement success rates.

    python evaluate_classic.py --load_dir experiments/classic_run

For each Craftax achievement, the achievement name is embedded with all-MiniLM-L6-v2
(the model used to embed skill names at training time) and matched to the skill whose
name and description are closest on average (cosine similarity). That skill is fixed
as the target for all envs assigned to that achievement. The SkillEnvWrapper resolver
selects the active sub-skill at each step, exactly as during training. All
achievements run in parallel in a single jax.lax.scan. An episode ends when the
goal skill is completed, the player dies, or after --max_steps steps. Results go to
<load_dir>/craftax_achievements.csv: achievement_name, matched_skill_name,
cosine_similarity, success_rate, num_episodes.
"""

import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import argparse
import csv
import json
import yaml
import numpy as np
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
from flax.training import checkpoints
from codesharp.resolver import SkillEnvWrapper, WrapperState
from codesharp.skill_loader import embed_skill_names
from codesharp.agent import PPO_Transformer
from codesharp.envs import make_env


def ach_to_natural(name: str) -> str:
    return name.lower().replace("_", " ")


def pascal_to_natural(name: str) -> str:
    import re
    spaced = re.sub(r'([A-Z])', r' \1', name).replace('_', ' ')
    return ' '.join(spaced.lower().split())


def count_successes(dones, terminal_achs, ach_idx, env_mask):
    episode_ends = dones.astype(bool)
    ach_done     = terminal_achs[:, :, ach_idx].astype(bool)
    ep_masked    = episode_ends & env_mask[None, :]
    suc_masked   = ep_masked & ach_done
    return int(suc_masked.sum()), int(ep_masked.sum())


def load_skills_json(path):
    """Load skills JSON, returning ({name: code_str}, {name: description_str})."""
    with open(path) as f:
        raw = json.load(f)
    if isinstance(raw, list):
        # History format: {iteration, skills: {name: code_str}, skill_dicts: {name: dict}}
        last = raw[-1]
        codes = last["skills"]
        descs = {k: v.get("Skill Description", k)
                 for k, v in last.get("skill_dicts", {}).items()}
        return codes, descs
    # Flat format: {name: {code: str, ...}} or {name: code_str}
    first_val = next(iter(raw.values()))
    if isinstance(first_val, dict) and "code" in first_val:
        codes = {k: v["code"] for k, v in raw.items()}
        descs = {k: v.get("Skill Description",
                           v.get("proposal_dict", {}).get("Skill Description", k))
                 for k, v in raw.items()}
        return codes, descs
    return raw, {}  # already {name: code_str}, no descriptions available


def main():
    parser = argparse.ArgumentParser(description="Craftax-Classic per-achievement evaluation.")
    parser.add_argument("--load_dir", type=str, required=True,
                        help="run directory (skill archive, model/ or model_latest/)")
    parser.add_argument("--config",   type=str, default="config/classic.yaml")
    parser.add_argument("--no_elite_skills", action="store_true", default=False,
                        help="Use the original skill versions instead of their elites.")
    parser.add_argument("--output",   type=str, default=None,
                        help="CSV path (default: <load_dir>/craftax_achievements.csv)")
    parser.add_argument("--envs_per_achievement", type=int, default=16,
                        help="Envs assigned per achievement. Total envs = number of achievements * this.")
    parser.add_argument("--episodes_per_achievement", type=int, default=200,
                        help="Minimum episodes to collect per achievement.")
    parser.add_argument("--max_steps", type=int, default=1000,
                        help="Steps per scan round.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    skills_path = os.path.join(args.load_dir, "base_skill_repertoire_history.json")
    elite_skills_path = os.path.join(args.load_dir, "elite_skill_repertoire_history.json")
    args.output = args.output or os.path.join(args.load_dir, "craftax_achievements.csv")

    with open(args.config) as f:
        config = yaml.safe_load(f)

    env_name = config.get("env_name", "Craftax-Classic-Symbolic-v1")
    if "Classic" in env_name:
        from craftax.craftax_classic.constants import Achievement
    else:
        from craftax.craftax.constants import Achievement

    achievements = list(Achievement)
    num_ach      = len(achievements)
    envs_per_ach = args.envs_per_achievement
    num_envs     = num_ach * envs_per_ach
    print(f"Evaluating {num_ach} achievements × {envs_per_ach} envs = {num_envs} total envs")

    rng = jax.random.PRNGKey(args.seed)

    # --- Load skill library ---
    print("Loading skill library...")
    skills_code_dict, base_descs = load_skills_json(skills_path)
    elite_dict = None
    if not args.no_elite_skills:
        elite_dict, _ = load_skills_json(elite_skills_path)
        print(f"Using elite skills from: {elite_skills_path}")
    else:
        print("Note: --no_elite_skills set; elite skills disabled.")

    # --- Environment (auto_reset=False: SkillEnvWrapper and our custom step handle resets) ---
    base_env   = make_env({**config, "env_name": env_name}, auto_reset=False)
    env_params = base_env.default_params

    # --- Build SkillEnvWrapper ---
    wrapper = SkillEnvWrapper(
        base_env=base_env,
        base_skills_dict=skills_code_dict,
        elite_skills_dict=elite_dict,
        reset_on_skill_end=True,   # keeps sampled skill fixed after completion
        reward_scaling=False,
        squared_reward=False,
        max_skill_steps=args.max_steps,
    )
    num_skills = wrapper.num_skills

    # --- Match each achievement to the closest skill by cosine similarity ---
    # Score each skill by the mean cosine of the achievement against BOTH the skill's
    # name (PascalCase un-camel-cased to natural language) and its natural-language
    # description, so a match can come from either signal.
    print("\nMatching achievements to skills by mean(name, description) embedding...")
    skill_name_texts = [pascal_to_natural(name) for name in wrapper.skill_names]
    skill_desc_texts = [base_descs.get(name, pascal_to_natural(name)) for name in wrapper.skill_names]
    skill_name_embs = np.asarray(embed_skill_names(skill_name_texts))  # (N, 384) normalized
    skill_desc_embs = np.asarray(embed_skill_names(skill_desc_texts))  # (N, 384) normalized

    def find_best_skill(ach_name):
        ach_emb = np.asarray(embed_skill_names([ach_to_natural(ach_name)])[0])  # (384,) normalized
        sims    = (skill_name_embs @ ach_emb + skill_desc_embs @ ach_emb) / 2.0   # (N,) mean cosine
        best_i  = int(np.argmax(sims))
        return best_i, wrapper.skill_names[best_i], float(sims[best_i])

    matched = [find_best_skill(a.name) for a in achievements]
    target_internal_per_ach = np.array([m[0] for m in matched], dtype=np.int32)  # (num_ach,)

    print(f"\n{'Achievement':<35s} {'Matched Skill':<28s} {'Cos':>6s}")
    print("-" * 72)
    for ach, (ti, sname, sim) in zip(achievements, matched):
        print(f"{ach.name:<35s} {sname:<28s} {sim:6.3f}")

    # --- Per-env assignment ---
    env_ach_idx        = np.repeat(np.arange(num_ach), envs_per_ach)             # (E,) int
    target_idx_per_env = jnp.asarray(target_internal_per_ach)[env_ach_idx]       # (E,) int32

    # --- Reset helper: initialise one env with a fixed target skill ---
    def _single_reset_with_target(key, target_internal_idx):
        obs, env_state = wrapper.base_env.reset(key, env_params)
        active_idx, _, _ = wrapper.resolve_skill_fn(target_internal_idx, env_state, env_state)
        act_emb = wrapper.skill_embeddings[active_idx]
        obs = jnp.concatenate([obs.ravel(), act_emb.ravel()])
        ws = WrapperState(
            key=key,
            sampled_skill_idx=target_internal_idx.astype(jnp.int32),
            active_skill_idx=active_idx.astype(jnp.int32),
            active_skill_embedding=act_emb,
            reward_sum=jnp.array(0.0, dtype=jnp.float32),
            activated_skills=jnp.zeros(num_skills, dtype=jnp.float32),
            solved_in_episode=jnp.zeros(num_skills, dtype=jnp.int32),
            active_skill_step_count=jnp.array(0, dtype=jnp.int32),
        )
        return obs, env_state, ws

    _vmapped_reset = jax.vmap(_single_reset_with_target, in_axes=(0, 0))

    def batch_reset(rng):
        rngs = jax.random.split(rng, num_envs)
        return _vmapped_reset(rngs, target_idx_per_env)

    # --- Custom single-env eval step ---
    # We step the env directly (not via wrapper._step_fn) so we can capture the true
    # terminal achievements of every episode before the auto-reset below.
    def _single_eval_step(key, env_state, wrapper_state, action):
        key, step_key = jax.random.split(key)

        # Step the base env to get the true post-action state
        obs_st, state_st, _, env_done, _ = wrapper.base_env.step(
            step_key, env_state, action, env_params
        )
        obs_st = obs_st.ravel()
        true_terminal_ach = state_st.achievements  # true achievements, no freeze

        sampled_idx = wrapper_state.sampled_skill_idx.astype(jnp.int32)

        # resolve_skill_fn returns (next_active_idx, goal_reward, sampled_skill_completed)
        # — same call used in _step_fn for episode termination under reset_on_skill_end=True
        next_active_idx, _, sampled_skill_completed = wrapper.resolve_skill_fn(
            sampled_idx, env_state, state_st
        )

        # Timeout check
        skill_timeout = (wrapper_state.active_skill_step_count + 1) > wrapper.max_skill_steps

        episode_done = jnp.logical_or(sampled_skill_completed, env_done)
        episode_done = jnp.logical_or(episode_done, skill_timeout)
        act_emb = wrapper.skill_embeddings[next_active_idx]
        obs = jnp.concatenate([obs_st, act_emb.ravel()])

        # Update step count (reset on skill completion/timeout)
        force_reset = jnp.logical_or(sampled_skill_completed, skill_timeout)
        step_count = jax.lax.cond(
            force_reset,
            lambda: jnp.array(0, dtype=jnp.int32),
            lambda: wrapper_state.active_skill_step_count + 1,
        )

        new_ws = WrapperState(
            key=key,
            sampled_skill_idx=sampled_idx,
            active_skill_idx=next_active_idx.astype(jnp.int32),
            active_skill_embedding=act_emb,
            reward_sum=wrapper_state.reward_sum,
            activated_skills=wrapper_state.activated_skills,
            solved_in_episode=wrapper_state.solved_in_episode,
            active_skill_step_count=step_count,
        )

        # Auto-reset on episode_done (keeping the same target skill)
        key, subkey = jax.random.split(key)
        obs_re, state_re, ws_re = _single_reset_with_target(subkey, sampled_idx)

        obs_f   = jax.lax.select(episode_done, obs_re, obs)
        state_f = jtu.tree_map(lambda r, s: jax.lax.select(episode_done, r, s), state_re, state_st)
        ws_f    = jtu.tree_map(lambda r, s: jax.lax.select(episode_done, r, s), ws_re, new_ws)

        return obs_f, state_f, ws_f, episode_done, true_terminal_ach

    _vmapped_step = jax.vmap(_single_eval_step)

    def batch_step(rng, env_states, wrapper_states, actions):
        rngs = jax.random.split(rng, num_envs)
        return _vmapped_step(rngs, env_states, wrapper_states, actions)

    # --- Network ---
    if config["model"] != "transformer":
        raise NotImplementedError("Only transformer model is supported. Got: " + config["model"])

    action_dim = base_env.action_space(env_params).n
    rng, subkey = jax.random.split(rng)

    load_agent = PPO_Transformer(action_dim, config)
    load_template = load_agent.init(
        subkey, config["num_envs"], base_env, env_params,
        config["max_grad"], config["learning_rate"], config["skill_embedding_dim"]
    )
    eval_config = {**config, "num_envs": num_envs}
    eval_agent  = PPO_Transformer(action_dim, eval_config)
    eval_template = eval_agent.init(
        subkey, num_envs, base_env, env_params,
        config["max_grad"], config["learning_rate"], config["skill_embedding_dim"]
    )
    network = eval_agent.actor_critic

    # --- Load checkpoint ---
    target   = {"train_state": load_template, "skill_iteration": 0}
    # Prefer 'model_latest' (the most recent weights) if it exists
    ckpt_dir = os.path.abspath(os.path.join(args.load_dir, "model_latest"))
    if not os.path.isdir(ckpt_dir):
        ckpt_dir = os.path.abspath(os.path.join(args.load_dir, "model"))
    if checkpoints.latest_checkpoint(ckpt_dir) is None:
        raise FileNotFoundError(f"No checkpoint found in {ckpt_dir}")
    restored = checkpoints.restore_checkpoint(ckpt_dir, target=target)
    train_state = eval_template.replace(params=restored["train_state"].params)
    print(f"\n✅ Loaded checkpoint (iteration {restored.get('skill_iteration', '?')})")

    # --- Build JIT'd scan step ---
    def _env_step(runner_state, unused):
        ts, env_states, wrapper_states, mem, mm, mm_idx, obs, done, step_idx, rng = runner_state

        # Memory mask update
        mm_idx = jnp.where(
            done, config["window_mem"],
            jnp.clip(mm_idx - 1, 0, config["window_mem"])
        ).astype(jnp.int32)
        mm = jnp.where(done[:, None, None, None], jnp.zeros_like(mm), mm)
        mm_ohot = jax.nn.one_hot(mm_idx, config["window_mem"] + 1, dtype=jnp.bool_)
        mm_ohot = mm_ohot[:, None, None, :].repeat(config["num_heads"], 1)
        mm = jnp.logical_or(mm, mm_ohot)

        rng, _rng = jax.random.split(rng)
        pi, value, mem_out = network.apply(
            ts.params, mem, obs, mm, method=network.model_forward_eval
        )
        action = pi.sample(seed=_rng)
        mem = jnp.roll(mem, -1, axis=1).at[:, -1].set(mem_out)

        rng, _rng = jax.random.split(rng)
        new_obs, new_envs, new_wss, ep_done, terminal_ach = batch_step(
            _rng, env_states, wrapper_states, action
        )

        new_runner = (ts, new_envs, new_wss, mem, mm, mm_idx, new_obs, ep_done, step_idx + 1, rng)
        return new_runner, (ep_done, terminal_ach)

    scan_fn = jax.jit(_env_step)

    # --- Evaluation loop ---
    total_s  = np.zeros(num_ach, dtype=np.int64)
    total_ep = np.zeros(num_ach, dtype=np.int64)
    env_ach_np = env_ach_idx

    round_num = 0
    while int(np.min(total_ep)) < args.episodes_per_achievement:
        round_num += 1
        rng, subkey = jax.random.split(rng)
        obs, env_states, wrapper_states = batch_reset(subkey)

        mem    = jnp.zeros((num_envs, config["window_mem"], config["num_layers"], config["embed_size"]))
        mm     = jnp.zeros((num_envs, config["num_heads"], 1, config["window_mem"] + 1), dtype=jnp.bool_)
        mm_idx = jnp.full((num_envs,), config["window_mem"] + 1, dtype=jnp.int32)
        done   = jnp.zeros((num_envs,), dtype=bool)
        step_i = jnp.array(0, dtype=jnp.int32)

        runner = (train_state, env_states, wrapper_states, mem, mm, mm_idx, obs, done, step_i, subkey)
        final, (dones, t_achs) = jax.lax.scan(scan_fn, runner, None, length=args.max_steps + 1)

        dones_np  = np.asarray(dones)   # (T, E)
        t_achs_np = np.asarray(t_achs)  # (T, E, num_ach)

        for i, ach in enumerate(achievements):
            env_mask = (env_ach_np == i)
            s, ep = count_successes(dones_np, t_achs_np, ach.value, env_mask)
            total_s[i]  += s
            total_ep[i] += ep

        min_ep = int(np.min(total_ep))
        print(f"Round {round_num}: min episodes = {min_ep}/{args.episodes_per_achievement}")

    # --- Write CSV ---
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(args.output, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["achievement_name", "matched_skill_name", "cosine_similarity",
                         "success_rate", "num_episodes"])
        print(f"\n{'Achievement':<35s} {'Skill':<28s} {'Cos':>6s}  {'Rate':>8s}")
        print("-" * 82)
        for i, ach in enumerate(achievements):
            ti, sname, sim = matched[i]
            rate = float(total_s[i]) / max(int(total_ep[i]), 1)
            writer.writerow([ach.name, sname, f"{sim:.4f}", f"{rate:.6f}", int(total_ep[i])])
            print(f"{ach.name:<35s} {sname:<28s} {sim:6.3f}  {rate*100:7.1f}%"
                  f"  ({int(total_s[i])}/{int(total_ep[i])})")

    rates = np.array([float(total_s[i]) / max(int(total_ep[i]), 1) for i in range(num_ach)])
    print(f"\nAverage success rate:      {rates.mean()*100:.2f}%")
    print(f"Median  success rate:      {np.median(rates)*100:.2f}%")
    print(f"Achievements above 50%:    {int((rates > 0.5).sum())}/{num_ach}")
    print(f"\n✅ Results saved to {args.output}")


if __name__ == "__main__":
    main()
