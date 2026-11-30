"""CSV logging of per-episode skill success rates and Craftax achievement rates."""
import os
import csv
from typing import Sequence, Dict, Any
import jax
import numpy as np
from typing import Optional

def _to_host_array(x):
    """Move JAX array to host and convert to numpy array."""
    return np.asarray(jax.device_get(x))


def format_episode_stats(episode: int,
                         skill_names: Sequence[str],
                         logging_state,
                         log_to_console: bool = True) -> Dict[str, Any]:
    """
    Build a serializable dict of episode stats.
    logging_state must have .attempts and .successes (JAX arrays or numpy arrays).
    If logging_state also exposes .sampled_attempts, .sampled_successes, and .env_rewards, those are included.
    
    Returns:
      {"episode": int, "stats": [ {skill_name, success_rate, total_attempts, total_successes,
                                  sampled_attempts?, sampled_successes?, sampled_success_rate?,
                                  sampled_avg_env_reward?}, ... ]}
    """
    # core arrays: attempts and successes
    attempts = _to_host_array(logging_state.attempts).astype(int)
    successes = _to_host_array(logging_state.successes).astype(int)

    # The logging_state now contains a *tiled* global state or an unbatched one.
    # We just take the first row (env 0) if tiled, or use as-is if unbatched.
    if attempts.ndim == 1:
        attempts_sum = attempts
    else:
        attempts_sum = attempts[0]  # Take the first env's data

    if successes.ndim == 1:
        successes_sum = successes
    else:
        successes_sum = successes[0] # Take the first env's data
    
    if attempts_sum.shape != successes_sum.shape:
        raise ValueError(f"attempts and successes must have the same shape after selection: {attempts_sum.shape} vs {successes_sum.shape}")

    # optional sampled counts and env rewards
    sampled_present = hasattr(logging_state, "sampled_attempts") and hasattr(logging_state, "sampled_successes")
    env_rewards_present = hasattr(logging_state, "env_rewards")

    if sampled_present:
        s_attempts = _to_host_array(logging_state.sampled_attempts).astype(int)
        s_successes = _to_host_array(logging_state.sampled_successes).astype(int)
        
        if s_attempts.ndim == 1:
            s_attempts_sum = s_attempts
        else:
            s_attempts_sum = s_attempts[0] # Take the first env's data
        if s_successes.ndim == 1:
            s_successes_sum = s_successes
        else:
            s_successes_sum = s_successes[0] # Take the first env's data
            
        if s_attempts_sum.shape != attempts_sum.shape or s_successes_sum.shape != attempts_sum.shape:
            raise ValueError("sampled_attempts / sampled_successes must match attempts shape after selection")

        if env_rewards_present:
            s_env_rewards = _to_host_array(logging_state.env_rewards).astype(int)
            
            if s_env_rewards.ndim == 1:
                s_env_rewards_sum = s_env_rewards
            else:
                s_env_rewards_sum = s_env_rewards[0] # Take the first env's data
                
            if s_env_rewards_sum.shape != attempts_sum.shape:
                raise ValueError("env_rewards must match attempts shape after selection")
        else:
            s_env_rewards_sum = None
    else:
        s_attempts_sum = s_successes_sum = s_env_rewards_sum = None

    n = attempts_sum.shape[0]
    stats = []
    for idx in range(n):
        name = skill_names[idx] if idx < len(skill_names) else f"skill_{idx}"
        att = int(attempts_sum[idx])
        suc = int(successes_sum[idx])
        sr = (float(suc) / float(att)) if att > 0 else None

        entry = {
            "skill_name": name,
            "success_rate": sr,
            "total_attempts": att,
            "total_successes": suc
        }

        if sampled_present:
            satt = int(s_attempts_sum[idx])
            ssuc = int(s_successes_sum[idx])
            ssr = (float(ssuc) / float(satt)) if satt > 0 else None
            entry["sampled_attempts"] = satt
            entry["sampled_successes"] = ssuc
            entry["sampled_success_rate"] = ssr

            if s_env_rewards_sum is not None:
                senv = int(s_env_rewards_sum[idx])
                senv_avg = (float(senv) / float(satt)) if satt > 0 else None
                entry["sampled_avg_env_reward"] = senv_avg
                
                # --- MODIFICATION: Only print if flag is True ---
                if log_to_console:
                    print(f"Skill {name}: SR {f'{ssr:.2%}' if ssr is not None else 'N/A'} (S:{ssuc}/A:{satt})")
            else:
                if log_to_console:
                    print(f"Skill {name}: SR {f'{ssr:.2%}' if ssr is not None else 'N/A'} (S:{ssuc}/A:{satt})")
        else:
            if log_to_console:
                print(f"Skill {name}: SR {f'{sr:.2%}' if sr is not None else 'N/A'} (S:{suc}/A:{att})")

        stats.append(entry)

    return {"episode": int(episode), "stats": stats}


def append_episode_to_csv(exp_path: str, episode_stats: Dict[str, Any], filename: str = "stats.csv"):
    """
    Append per-skill rows to a CSV file inside the given experiment folder.
    Creates the folder if it doesn't exist and writes the header if the file doesn't exist.
    
    --- MODIFIED to be fully dynamic based on keys in the stats dict ---
    """
    stats_list = episode_stats.get("stats", [])
    if not stats_list:
        return # Nothing to log
        
    # --- MODIFICATION: Dynamically build header ---
    # Use all keys from the first stat entry, but ensure "skill_name" is second
    base_cols = ["episode", "skill_name"]
    
    # Get all other keys from the first entry
    other_cols = sorted([key for key in stats_list[0].keys() if key not in base_cols])
    header = base_cols + other_cols
    # --- END MODIFICATION ---

    os.makedirs(exp_path, exist_ok=True)
    path = os.path.join(exp_path, filename)
    file_exists = os.path.exists(path)

    with open(path, mode="a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if not file_exists:
            writer.writeheader()
        
        ep = episode_stats["episode"]
        for s in stats_list:
            # Start with episode and skill_name
            row = {
                "episode": ep,
                "skill_name": s.get("skill_name", "UNKNOWN"),
            }
            
            # --- MODIFICATION: Dynamically write all other columns ---
            for key in other_cols:
                val = s.get(key)
                if isinstance(val, float):
                    row[key] = f"{val:.6f}"
                elif val is None:
                    row[key] = ""
                else:
                    row[key] = val
            # --- END MODIFICATION ---
            
            writer.writerow(row)


def log_achievement_csv(
    exp_path: str,
    episode: int,
    num_episodes: int,
    ach_counts,           # int array, length = num achievements
    ach_names: Sequence[str],
    filename: str = "achievements.csv",
):
    """Append one row per achievement plus an avg_per_episode summary row.

    Columns: episode, num_episodes, achievement, count, rate
    """
    os.makedirs(exp_path, exist_ok=True)
    path = os.path.join(exp_path, filename)
    write_header = not os.path.exists(path)
    total_ach = sum(int(c) for c in ach_counts)
    avg = total_ach / num_episodes if num_episodes > 0 else 0.0
    with open(path, mode="a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["episode", "num_episodes", "achievement", "count", "rate"])
        for name, cnt in zip(ach_names, ach_counts):
            rate = float(cnt) / num_episodes if num_episodes > 0 else 0.0
            writer.writerow([episode, num_episodes, name, int(cnt), f"{rate:.6f}"])
        writer.writerow([episode, num_episodes, "avg_per_episode", f"{avg:.4f}", ""])


def log_episode_csv(episode: int,
                    skill_names: Sequence[str],
                    cumulative_logging_state,
                    step_logging_state: Optional[Any],  # logging state of this episode only (delta)
                    csv_path: str,
                    filename: str = "stats.csv") -> Dict[str, Any]:
    """
    Formats episode stats for both cumulative and step, prints both,
    and appends a merged row to csv_path.
    
    NOTE: must be called on the host (not inside jax.jit/pmap).
    Returns the CUMULATIVE episode stats dict (for W&B).
    
    --- HEAVILY MODIFIED ---
    """
    
    # 1. Get CUMULATIVE stats (no console logging yet)
    cumulative_stats_dict = format_episode_stats(
        episode, skill_names, cumulative_logging_state, log_to_console=False
    )
    
    # 2. Get STEP stats (no console logging yet)
    if step_logging_state is not None:
        step_stats_dict = format_episode_stats(
            episode, skill_names, step_logging_state, log_to_console=False
        )
    else:
        # Create empty stats if no step state is provided
        step_stats_dict = {"stats": [{} for _ in cumulative_stats_dict["stats"]]}
    
    # 3. Merge stats for CSV
    merged_stats_list = []
    cum_stats_list = cumulative_stats_dict["stats"]
    step_stats_list = step_stats_dict["stats"]

    for i in range(len(cum_stats_list)):
        cum = cum_stats_list[i]
        step = step_stats_list[i] if i < len(step_stats_list) else {}
        
        merged_entry = { "skill_name": cum["skill_name"] }
        
        # Add keys from cumulative, prefixed with "total_"
        for key, val in cum.items():
            if key == "skill_name": continue
            # Rename keys for clarity in CSV
            if key == "success_rate": new_key = "total_success_rate"
            elif key == "total_attempts": new_key = "total_attempts" # Already has "total"
            elif key == "total_successes": new_key = "total_successes" # Already has "total"
            elif key == "sampled_attempts": new_key = "total_sampled_attempts"
            elif key == "sampled_successes": new_key = "total_sampled_successes"
            elif key == "sampled_success_rate": new_key = "total_sampled_success_rate"
            elif key == "sampled_avg_env_reward": new_key = "total_sampled_avg_env_reward"
            else: new_key = f"total_{key}"
            merged_entry[new_key] = val
        
        # Add keys from step, prefixed with "step_"
        for key, val in step.items():
            if key == "skill_name": continue
            # Rename keys for clarity in CSV
            if key == "success_rate": new_key = "step_success_rate"
            elif key == "total_attempts": new_key = "step_attempts" # Remove "total_"
            elif key == "total_successes": new_key = "step_successes" # Remove "total_"
            elif key == "sampled_attempts": new_key = "step_sampled_attempts"
            elif key == "sampled_successes": new_key = "step_sampled_successes"
            elif key == "sampled_success_rate": new_key = "step_sampled_success_rate"
            elif key == "sampled_avg_env_reward": new_key = "step_sampled_avg_env_reward"
            else: new_key = f"step_{key}"
            merged_entry[new_key] = val
        
        merged_stats_list.append(merged_entry)
        
    final_episode_stats = {"episode": episode, "stats": merged_stats_list}
    
    # 4. Append merged stats to CSV
    append_episode_to_csv(csv_path, final_episode_stats, filename)
    
    # 5. Manually print to console (as requested)
    if step_logging_state is not None:
        print("\n--- Stats for this Episode Step ---")
        for s in step_stats_list:
            ssr = s.get("sampled_success_rate")
            ssuc = s.get("sampled_successes")
            satt = s.get("sampled_attempts")
            if satt is not None: # Check if sampled stats exist
                print(f"Skill {s['skill_name']}: SR {f'{ssr:.2%}' if ssr is not None else 'N/A'} (S:{ssuc}/A:{satt})")
            else: # Fallback to total stats
                sr, suc, att = s.get('success_rate'), s.get('total_successes'), s.get('total_attempts')
                print(f"Skill {s['skill_name']}: SR {f'{sr:.2%}' if sr is not None else 'N/A'} (S:{suc}/A:{att})")

    print("\n--- Total Cumulative Stats ---")
    for s in cum_stats_list:
        ssr = s.get("sampled_success_rate")
        ssuc = s.get("sampled_successes")
        satt = s.get("sampled_attempts")
        if satt is not None:
            print(f"Skill {s['skill_name']}: SR {f'{ssr:.2%}' if ssr is not None else 'N/A'} (S:{ssuc}/A:{satt})")
        else:
            sr, suc, att = s.get('success_rate'), s.get('total_successes'), s.get('total_attempts')
            print(f"Skill {s['skill_name']}: SR {f'{sr:.2%}' if sr is not None else 'N/A'} (S:{suc}/A:{att})")

    # 6. Return CUMULATIVE stats for W&B logging in train.py
    return cumulative_stats_dict, step_stats_dict