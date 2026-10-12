from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import A2C as SB3A2C
from stable_baselines3 import DQN as SB3DQN
from stable_baselines3 import PPO as SB3PPO
from stable_baselines3 import SAC as SB3SAC
from sb3_contrib import TRPO as SB3TRPO

import _bootstrap  # noqa: F401 - enables direct execution from the checkout
import cleaning_robots_gym  # noqa: F401 - registers CleaningRobots-v0
from common.sb3_experiments import make_v0_env


CODE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_ROOT = CODE_DIR / "logs" / "multiseed_v2"
DEFAULT_OUTPUT_DIR = CODE_DIR / "logs" / "policy_quality_v2"
DEFAULT_SEEDS = (12345, 12346, 12347)


@dataclass(frozen=True)
class AlgorithmSpec:
    key: str
    label: str
    model_class: Optional[type]
    model_filename: Optional[str]
    subdir: Optional[str]


ALGORITHMS: Dict[str, AlgorithmSpec] = {
    "dqn": AlgorithmSpec("dqn", "DQN", SB3DQN, "dqn_v2_policy.zip", "dqn"),
    "ppo": AlgorithmSpec("ppo", "PPO", SB3PPO, "ppo_v2_policy.zip", "ppo"),
    "trpo": AlgorithmSpec("trpo", "TRPO", SB3TRPO, "trpo_v2_policy.zip", "trpo"),
    "a2c": AlgorithmSpec("a2c", "A2C", SB3A2C, "a2c_v2_policy.zip", "a2c"),
    "sac": AlgorithmSpec("sac", "SAC", SB3SAC, "sac_v2_policy.zip", "sac"),
    "random": AlgorithmSpec("random", "Random", None, None, None),
}

METRIC_DEFINITIONS = {
    "time_to_all_clean": (
        "First step index where every non-dock and non-obstacle grid cell has dirt level 0; "
        "0 means the reset state was already fully clean."
    ),
    "time_to_all_clean_censored": (
        "Same metric, but episodes that never become fully clean are recorded as their rollout length."
    ),
    "clean_cell_time_ratio": (
        "Number of clean cell-observations divided by all cleanable cell-observations over the rollout."
    ),
    "all_clean_time_ratio": (
        "Fraction of observed timesteps where the whole cleanable grid is clean."
    ),
    "battery_depletions": (
        "Number of times the environment reports battery_depleted/manual_reset during the rollout."
    ),
}

PER_ALGO_CSV_COLUMNS = [
    "algorithm",
    "seed",
    "num_episodes",
    "steps_per_episode",
    "mean_reward",
    "std_reward",
    "mean_time_to_all_clean_censored",
    "mean_time_to_all_clean_success_only",
    "all_clean_success_rate",
    "mean_clean_cell_time_ratio",
    "mean_all_clean_time_ratio",
    "total_battery_depletions",
    "mean_battery_depletions_per_episode",
    "runtime_seconds",
    "model_path",
]

COMPARISON_CSV_COLUMNS = [
    "algorithm",
    "num_seeds",
    "seeds",
    "total_eval_episodes",
    "mean_reward",
    "std_reward_across_seeds",
    "mean_time_to_all_clean_censored",
    "std_time_to_all_clean_censored_across_seeds",
    "mean_time_to_all_clean_success_only",
    "all_clean_success_rate",
    "mean_clean_cell_time_ratio",
    "mean_all_clean_time_ratio",
    "mean_battery_depletions_per_episode",
    "total_battery_depletions",
    "mean_runtime_seconds",
]

LATEX_ALGORITHM_LABELS = {
    "DQN": r"DQN \citep{Mnih2015DQN}",
    "PPO": r"PPO \citep{Schulman2017PPO}",
    "TRPO": r"TRPO \citep{Schulman2015TRPO}",
    "A2C": r"A2C \citep{Mnih2016A3C}",
    "SAC": r"SAC \citep{Haarnoja2018SAC}",
    "Random": "Random",
}


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _mean(values: Sequence[float]) -> Optional[float]:
    clean_values = [float(value) for value in values if value is not None and np.isfinite(value)]
    return float(np.mean(clean_values)) if clean_values else None


def _std(values: Sequence[float]) -> Optional[float]:
    clean_values = [float(value) for value in values if value is not None and np.isfinite(value)]
    return float(np.std(clean_values)) if clean_values else None


def _unwrap_env(wrapped_env: gym.Env) -> Any:
    current = wrapped_env
    while hasattr(current, "env"):
        current = current.env
    return current


def _clean_counts(base_env: Any, state: Any) -> Dict[str, Any]:
    if state is None or getattr(state, "is_failure", False):
        return {
            "clean_cells": 0,
            "cleanable_cells": 0,
            "total_dirt": 0,
            "all_clean": False,
        }

    obstacle_set = set(state.obstacles)
    cleanable_cells = [
        cell for cell in base_env.cells if cell != base_env.dock_pos and cell not in obstacle_set
    ]
    clean_cells = 0
    total_dirt = 0
    for cell in cleanable_cells:
        dirt_level = int(state.dirt[base_env.cell_to_idx[cell]])
        total_dirt += dirt_level
        clean_cells += int(dirt_level == 0)

    return {
        "clean_cells": clean_cells,
        "cleanable_cells": len(cleanable_cells),
        "total_dirt": total_dirt,
        "all_clean": clean_cells == len(cleanable_cells),
    }


def _episode_seed(training_seed: int, eval_seed_offset: int, episode_idx: int) -> int:
    return int(training_seed) + int(eval_seed_offset) + int(episode_idx)


def _model_action_fn(model: Any) -> Callable[[np.ndarray, gym.Env], int]:
    def choose_action(obs: np.ndarray, rollout_env: gym.Env):
        # Get model action (may be scalar, array, or nested)
        action, _ = model.predict(obs, deterministic=True)

        # If environment expects continuous action (Box), return array/float
        a_space = getattr(rollout_env, "action_space", None)
        if hasattr(a_space, "shape") and isinstance(a_space, gym.spaces.Box):
            # Ensure returned action matches Box shape
            arr = np.asarray(action, dtype=np.float32)
            if arr.shape == a_space.shape:
                return arr
            # try to coerce scalar to the required shape
            try:
                return np.full(a_space.shape, float(np.asarray(arr).reshape(-1)[0]), dtype=np.float32)
            except Exception:
                return arr.astype(np.float32)

        # Otherwise treat as discrete: coerce to int and clamp
        try:
            arr = np.asarray(action)
            val = arr.reshape(-1)[0]
        except Exception:
            val = action
        try:
            chosen = int(np.asarray(val).item())
        except Exception:
            chosen = int(np.round(float(val)))
        try:
            if hasattr(a_space, "n"):
                chosen = int(np.clip(chosen, 0, int(a_space.n) - 1))
        except Exception:
            pass
        return chosen

    return choose_action


def _random_action_fn(obs: np.ndarray, rollout_env: gym.Env) -> int:
    del obs
    return int(rollout_env.action_space.sample())


def _run_episode(
    rollout_env: gym.Env,
    choose_action: Callable[[np.ndarray, gym.Env], int],
    seed: int,
    steps_per_episode: int,
) -> Dict[str, Any]:
    rollout_env.action_space.seed(seed)
    obs, _ = rollout_env.reset(seed=seed)
    base_env = _unwrap_env(rollout_env)

    initial_state = getattr(base_env, "_current_state", None)
    initial_clean = _clean_counts(base_env, initial_state)

    observed_states = 1
    clean_cell_observations = int(initial_clean["clean_cells"])
    cleanable_cell_observations = int(initial_clean["cleanable_cells"])
    all_clean_observations = int(initial_clean["all_clean"])
    time_to_all_clean = 0 if initial_clean["all_clean"] else None

    episode_reward = 0.0
    battery_depletions = 0
    episode_steps = 0

    for step_idx in range(1, int(steps_per_episode) + 1):
        action = choose_action(obs, rollout_env)
        obs, reward, terminated, truncated, info = rollout_env.step(action)
        episode_reward += float(reward)
        episode_steps = step_idx

        state = info.get("state", getattr(base_env, "_current_state", None))
        clean = _clean_counts(base_env, state)
        observed_states += 1
        clean_cell_observations += int(clean["clean_cells"])
        cleanable_cell_observations += int(clean["cleanable_cells"])
        all_clean_observations += int(clean["all_clean"])

        if clean["all_clean"] and time_to_all_clean is None:
            time_to_all_clean = step_idx
        if bool(info.get("battery_depleted", False) or info.get("manual_reset", False)):
            battery_depletions += 1
        if terminated or truncated:
            break

    clean_cell_time_ratio = (
        clean_cell_observations / cleanable_cell_observations
        if cleanable_cell_observations > 0
        else 0.0
    )
    all_clean_time_ratio = all_clean_observations / observed_states if observed_states > 0 else 0.0
    censored_time = time_to_all_clean if time_to_all_clean is not None else episode_steps

    return {
        "reward": float(episode_reward),
        "steps": int(episode_steps),
        "time_to_all_clean": time_to_all_clean,
        "time_to_all_clean_censored": int(censored_time),
        "all_clean_success": bool(time_to_all_clean is not None),
        "clean_cell_time_ratio": float(clean_cell_time_ratio),
        "all_clean_time_ratio": float(all_clean_time_ratio),
        "battery_depletions": int(battery_depletions),
    }


def summarize_episode_metrics(episode_metrics: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not episode_metrics:
        raise ValueError("Cannot summarize an empty episode list.")

    rewards = [item["reward"] for item in episode_metrics]
    censored_times = [item["time_to_all_clean_censored"] for item in episode_metrics]
    successful_times = [
        item["time_to_all_clean"]
        for item in episode_metrics
        if item["time_to_all_clean"] is not None
    ]
    clean_ratios = [item["clean_cell_time_ratio"] for item in episode_metrics]
    all_clean_ratios = [item["all_clean_time_ratio"] for item in episode_metrics]
    battery_depletions = [item["battery_depletions"] for item in episode_metrics]

    return {
        "num_episodes": int(len(episode_metrics)),
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_time_to_all_clean_censored": float(np.mean(censored_times)),
        "mean_time_to_all_clean_success_only": _mean(successful_times),
        "all_clean_success_rate": float(len(successful_times) / len(episode_metrics)),
        "mean_clean_cell_time_ratio": float(np.mean(clean_ratios)),
        "mean_all_clean_time_ratio": float(np.mean(all_clean_ratios)),
        "total_battery_depletions": int(np.sum(battery_depletions)),
        "mean_battery_depletions_per_episode": float(np.mean(battery_depletions)),
    }


def _resolve_model_path(
    spec: AlgorithmSpec,
    seed: int,
    model_root: Path,
    explicit_model_path: Optional[Path],
) -> Optional[Path]:
    if spec.model_class is None:
        return None
    if explicit_model_path is not None:
        if not explicit_model_path.exists():
            raise FileNotFoundError(f"Model path does not exist: {explicit_model_path}")
        return explicit_model_path

    if spec.subdir is None or spec.model_filename is None:
        raise ValueError(f"Algorithm {spec.label} does not define a model location.")

    seed_dir = model_root / spec.subdir / f"seed_{int(seed)}"
    candidates = [
        seed_dir / spec.model_filename,
        seed_dir / spec.model_filename.replace(".zip", ""),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find model for {spec.label} seed {seed}. Checked: "
        + ", ".join(str(candidate) for candidate in candidates)
    )


def evaluate_seed_run(
    spec: AlgorithmSpec,
    seed: int,
    num_episodes: int,
    steps_per_episode: int,
    eval_seed_offset: int,
    model_root: Path,
    explicit_model_path: Optional[Path],
    save_episode_metrics: bool,
) -> Dict[str, Any]:
    model_path = _resolve_model_path(spec, seed, model_root, explicit_model_path)
    model = None
    if spec.model_class is not None:
        model = spec.model_class.load(str(model_path), device="cpu")
        choose_action = _model_action_fn(model)
    else:
        choose_action = _random_action_fn

    # Use continuous_actions wrapper for algorithms that were trained with continuous action wrappers (SAC)
    continuous = spec.key.lower() == "sac"
    rollout_env = make_v0_env(seed=seed + eval_seed_offset, reward_clip=None, continuous_actions=continuous)
    episode_metrics: List[Dict[str, Any]] = []
    start_time = time.perf_counter()
    try:
        for episode_idx in range(int(num_episodes)):
            current_seed = _episode_seed(seed, eval_seed_offset, episode_idx)
            metrics = _run_episode(
                rollout_env=rollout_env,
                choose_action=choose_action,
                seed=current_seed,
                steps_per_episode=steps_per_episode,
            )
            metrics["episode"] = int(episode_idx + 1)
            metrics["eval_seed"] = int(current_seed)
            episode_metrics.append(metrics)
    finally:
        rollout_env.close()

    runtime_seconds = time.perf_counter() - start_time
    summary = summarize_episode_metrics(episode_metrics)
    summary["runtime_seconds"] = float(runtime_seconds)

    return {
        "algorithm": spec.label,
        "seed": int(seed),
        "model_path": str(model_path) if model_path is not None else None,
        "summary": summary,
        "episode_metrics": episode_metrics if save_episode_metrics else [],
    }


def aggregate_seed_runs(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not runs:
        raise ValueError("Cannot aggregate an empty run list.")

    summaries = [run["summary"] for run in runs]
    seeds = [int(run["seed"]) for run in runs]
    num_episodes = [int(summary["num_episodes"]) for summary in summaries]

    def summary_values(key: str) -> List[float]:
        return [summary[key] for summary in summaries if summary.get(key) is not None]

    aggregate = {
        "num_seeds": int(len(runs)),
        "seeds": seeds,
        "total_eval_episodes": int(sum(num_episodes)),
        "mean_reward": _mean(summary_values("mean_reward")),
        "std_reward_across_seeds": _std(summary_values("mean_reward")),
        "mean_time_to_all_clean_censored": _mean(
            summary_values("mean_time_to_all_clean_censored")
        ),
        "std_time_to_all_clean_censored_across_seeds": _std(
            summary_values("mean_time_to_all_clean_censored")
        ),
        "mean_time_to_all_clean_success_only": _mean(
            summary_values("mean_time_to_all_clean_success_only")
        ),
        "all_clean_success_rate": _mean(summary_values("all_clean_success_rate")),
        "mean_clean_cell_time_ratio": _mean(summary_values("mean_clean_cell_time_ratio")),
        "mean_all_clean_time_ratio": _mean(summary_values("mean_all_clean_time_ratio")),
        "mean_battery_depletions_per_episode": _mean(
            summary_values("mean_battery_depletions_per_episode")
        ),
        "total_battery_depletions": int(
            sum(int(summary["total_battery_depletions"]) for summary in summaries)
        ),
        "mean_runtime_seconds": _mean(summary_values("runtime_seconds")),
    }
    return aggregate


def write_per_algo_csv(result: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=PER_ALGO_CSV_COLUMNS)
        writer.writeheader()
        for run in result["runs"]:
            summary = run["summary"]
            writer.writerow(
                {
                    "algorithm": run["algorithm"],
                    "seed": run["seed"],
                    "num_episodes": summary["num_episodes"],
                    "steps_per_episode": result["config"]["steps_per_episode"],
                    "mean_reward": summary["mean_reward"],
                    "std_reward": summary["std_reward"],
                    "mean_time_to_all_clean_censored": summary[
                        "mean_time_to_all_clean_censored"
                    ],
                    "mean_time_to_all_clean_success_only": summary[
                        "mean_time_to_all_clean_success_only"
                    ],
                    "all_clean_success_rate": summary["all_clean_success_rate"],
                    "mean_clean_cell_time_ratio": summary["mean_clean_cell_time_ratio"],
                    "mean_all_clean_time_ratio": summary["mean_all_clean_time_ratio"],
                    "total_battery_depletions": summary["total_battery_depletions"],
                    "mean_battery_depletions_per_episode": summary[
                        "mean_battery_depletions_per_episode"
                    ],
                    "runtime_seconds": summary["runtime_seconds"],
                    "model_path": run["model_path"] or "",
                }
            )


def evaluate_algorithm(
    algo_key: str,
    seeds: Iterable[int],
    num_episodes: int = 1000,
    steps_per_episode: int = 500,
    eval_seed_offset: int = 10_000,
    model_root: str | Path = DEFAULT_MODEL_ROOT,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    explicit_model_path: Optional[str | Path] = None,
    save_episode_metrics: bool = True,
) -> Dict[str, Any]:
    spec = ALGORITHMS[algo_key]
    output_dir = Path(output_dir)
    model_root = Path(model_root)
    model_path = Path(explicit_model_path) if explicit_model_path is not None else None
    output_dir.mkdir(parents=True, exist_ok=True)

    runs: List[Dict[str, Any]] = []
    for seed in seeds:
        print(
            f"[{spec.label}] Evaluating seed {seed} "
            f"({num_episodes} episodes x {steps_per_episode} steps)",
            flush=True,
        )
        runs.append(
            evaluate_seed_run(
                spec=spec,
                seed=int(seed),
                num_episodes=num_episodes,
                steps_per_episode=steps_per_episode,
                eval_seed_offset=eval_seed_offset,
                model_root=model_root,
                explicit_model_path=model_path,
                save_episode_metrics=save_episode_metrics,
            )
        )

    result = {
        "algorithm": spec.label,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "metric_definitions": METRIC_DEFINITIONS,
        "config": {
            "num_episodes": int(num_episodes),
            "steps_per_episode": int(steps_per_episode),
            "eval_seed_offset": int(eval_seed_offset),
            "model_root": str(model_root),
            "output_dir": str(output_dir),
            "explicit_model_path": str(model_path) if model_path is not None else None,
            "save_episode_metrics": bool(save_episode_metrics),
        },
        "runs": runs,
        "aggregate": aggregate_seed_runs(runs),
    }

    json_path = output_dir / f"policy_quality_{algo_key}.json"
    csv_path = output_dir / f"policy_quality_{algo_key}.csv"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, default=_json_default)
    write_per_algo_csv(result, csv_path)

    print(f"[OK] Saved {spec.label} policy-quality result to {json_path}")
    print(f"[OK] Saved {spec.label} seed summary CSV to {csv_path}")
    return result


def _load_policy_quality_files(output_dir: Path) -> Dict[str, Dict[str, Any]]:
    loaded: Dict[str, Dict[str, Any]] = {}
    for key, spec in ALGORITHMS.items():
        path = output_dir / f"policy_quality_{key}.json"
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as file:
            loaded[spec.label] = json.load(file)
    return loaded


def write_comparison_csv(comparison: Dict[str, Any], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COMPARISON_CSV_COLUMNS)
        writer.writeheader()
        for row in comparison["rows"]:
            writer.writerow({column: row.get(column, "") for column in COMPARISON_CSV_COLUMNS})


def _format_number(value: Any, decimals: int = 3) -> str:
    if value is None:
        return "--"
    return f"{float(value):.{decimals}f}"


def write_latex_table(comparison: Dict[str, Any], path: Path) -> None:
    rows = comparison["rows"]
    lines = [
        r"\begin{tabular}{lcccc}",
        r"\hline",
        (
            r"\textbf{Method} & \textbf{Time to all clean} $\downarrow$ & "
            r"\textbf{Clean-cell ratio} $\uparrow$ & "
            r"\textbf{Battery resets/episode} $\downarrow$ & "
            r"\textbf{Success rate} $\uparrow$\\"
        ),
        r"\hline",
    ]
    for row in rows:
        algorithm_label = LATEX_ALGORITHM_LABELS.get(row["algorithm"], row["algorithm"])
        lines.append(
            f"{algorithm_label} & "
            f"{_format_number(row['mean_time_to_all_clean_censored'], 2)} & "
            f"{_format_number(row['mean_clean_cell_time_ratio'], 4)} & "
            f"{_format_number(row['mean_battery_depletions_per_episode'], 4)} & "
            f"{_format_number(row['all_clean_success_rate'], 4)}\\\\"
        )
    lines.extend(
        [
            r"\hline",
            r"\end{tabular}",
            "",
            (
                r"% Time to all clean is censored at the rollout horizon for episodes "
                r"that never reach a fully clean grid."
            ),
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_comparison(comparison: Dict[str, Any], path: Path) -> None:
    rows = comparison["rows"]
    labels = [row["algorithm"] for row in rows]
    time_to_clean = [row["mean_time_to_all_clean_censored"] for row in rows]
    clean_ratio = [row["mean_clean_cell_time_ratio"] for row in rows]
    battery_resets = [row["mean_battery_depletions_per_episode"] for row in rows]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    metrics = [
        (time_to_clean, "Time to All Clean", "Steps", False),
        (clean_ratio, "Clean-Cell Time Ratio", "Ratio", True),
        (battery_resets, "Battery Resets", "Per Episode", False),
    ]
    for ax, (values, title, ylabel, bounded) in zip(axes, metrics):
        ax.bar(labels, values)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.3)
        ax.tick_params(axis="x", rotation=20)
        if bounded:
            ax.set_ylim(0.0, 1.0)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def compare_existing_results(output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> Dict[str, Any]:
    output_dir = Path(output_dir)
    loaded = _load_policy_quality_files(output_dir)
    if not loaded:
        raise FileNotFoundError(f"No policy_quality_*.json files found under {output_dir}")

    order = ["Random", "DQN", "PPO", "TRPO", "A2C", "SAC"]
    rows: List[Dict[str, Any]] = []
    for label in order:
        result = loaded.get(label)
        if result is None:
            continue
        aggregate = result["aggregate"]
        row = {
            "algorithm": label,
            "num_seeds": aggregate["num_seeds"],
            "seeds": " ".join(str(seed) for seed in aggregate["seeds"]),
            "total_eval_episodes": aggregate["total_eval_episodes"],
            "mean_reward": aggregate["mean_reward"],
            "std_reward_across_seeds": aggregate["std_reward_across_seeds"],
            "mean_time_to_all_clean_censored": aggregate[
                "mean_time_to_all_clean_censored"
            ],
            "std_time_to_all_clean_censored_across_seeds": aggregate[
                "std_time_to_all_clean_censored_across_seeds"
            ],
            "mean_time_to_all_clean_success_only": aggregate[
                "mean_time_to_all_clean_success_only"
            ],
            "all_clean_success_rate": aggregate["all_clean_success_rate"],
            "mean_clean_cell_time_ratio": aggregate["mean_clean_cell_time_ratio"],
            "mean_all_clean_time_ratio": aggregate["mean_all_clean_time_ratio"],
            "mean_battery_depletions_per_episode": aggregate[
                "mean_battery_depletions_per_episode"
            ],
            "total_battery_depletions": aggregate["total_battery_depletions"],
            "mean_runtime_seconds": aggregate["mean_runtime_seconds"],
        }
        rows.append(row)

    comparison = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "metric_definitions": METRIC_DEFINITIONS,
        "rows": rows,
    }

    json_path = output_dir / "policy_quality_comparison.json"
    csv_path = output_dir / "policy_quality_comparison.csv"
    tex_path = output_dir / "policy_quality_table.tex"
    plot_path = output_dir / "policy_quality_comparison.png"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(comparison, file, indent=2, default=_json_default)
    write_comparison_csv(comparison, csv_path)
    write_latex_table(comparison, tex_path)
    plot_comparison(comparison, plot_path)

    print(f"[OK] Saved comparison JSON to {json_path}")
    print(f"[OK] Saved comparison CSV to {csv_path}")
    print(f"[OK] Saved LaTeX table to {tex_path}")
    print(f"[OK] Saved comparison plot to {plot_path}")
    return comparison


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate converged DQN/PPO/TRPO/A2C policies on policy-quality metrics "
            "without retraining."
        )
    )
    parser.add_argument(
        "--algo",
        choices=[*ALGORITHMS.keys(), "all"],
        help="Algorithm to evaluate. Use --compare_only after per-algorithm runs.",
    )
    parser.add_argument(
        "--compare_only",
        action="store_true",
        help="Only aggregate existing policy_quality_*.json files in output_dir.",
    )
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--steps_per_episode", type=int, default=500)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--eval_seed_offset", type=int, default=10_000)
    parser.add_argument("--model_root", type=str, default=str(DEFAULT_MODEL_ROOT))
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--no_episode_metrics",
        action="store_true",
        help="Store only seed summaries in JSON instead of all per-episode rows.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.compare_only:
        compare_existing_results(args.output_dir)
        return
    if args.algo is None:
        raise SystemExit("Please pass --algo {dqn,ppo,trpo,a2c,random,all} or --compare_only.")
    if args.model_path is not None and args.algo in {"all", "random"}:
        raise SystemExit("--model_path can only be used with one trained algorithm at a time.")

    algo_keys = list(ALGORITHMS.keys()) if args.algo == "all" else [args.algo]
    for algo_key in algo_keys:
        evaluate_algorithm(
            algo_key=algo_key,
            seeds=args.seeds,
            num_episodes=args.episodes,
            steps_per_episode=args.steps_per_episode,
            eval_seed_offset=args.eval_seed_offset,
            model_root=args.model_root,
            output_dir=args.output_dir,
            explicit_model_path=args.model_path,
            save_episode_metrics=not args.no_episode_metrics,
        )

    if args.algo == "all":
        compare_existing_results(args.output_dir)


if __name__ == "__main__":
    main()
