from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
MULTISEED_DIR = ROOT / "logs" / "multiseed_v2"
OUTPUT_FIG = ROOT.parent / "tex" / "figs" / "deep_rl_v2_multiseed_learning_curves.png"


ALGORITHMS: Dict[str, Dict[str, str]] = {
    "DQN": {
        "subdir": "dqn",
        "filename": "dqn_v2_results.json",
        "key": "DQN",
        "label": "DQN",
        "color": "#1f77b4",
    },
    "TRPO": {
        "subdir": "trpo",
        "filename": "trpo_v2_results.json",
        "key": "TRPO",
        "label": "TRPO",
        "color": "#17becf",
    },
    "REINFORCE with baseline": {
        "subdir": "deep_pg_baseline",
        "filename": "deep_pg_v2_results.json",
        "key": "Deep Policy Gradient",
        "label": "REINFORCE + baseline",
        "color": "#2ca02c",
    },
    "REINFORCE without baseline": {
        "subdir": "deep_pg_no_baseline",
        "filename": "deep_pg_no_baseline_v2_results.json",
        "key": "Deep Policy Gradient",
        "label": "REINFORCE no baseline",
        "color": "#d62728",
    },
    "PPO": {
        "subdir": "ppo",
        "filename": "ppo_v2_results.json",
        "key": "PPO",
        "label": "PPO",
        "color": "#9467bd",
    },
    "A2C": {
        "subdir": "a2c",
        "filename": "a2c_v2_results.json",
        "key": "A2C",
        "label": "A2C",
        "color": "#8c564b",
    },
}


def moving_average(data: np.ndarray, window: int = 50) -> np.ndarray:
    if data.size < window:
        return data.astype(float)
    kernel = np.ones(window, dtype=float) / float(window)
    return np.convolve(data.astype(float), kernel, mode="valid")


def load_runs(subdir: str, filename: str, key: str) -> List[np.ndarray]:
    run_arrays: List[np.ndarray] = []
    for seed_dir in sorted((MULTISEED_DIR / subdir).glob("seed_*")):
        result_file = seed_dir / filename
        if not result_file.exists():
            continue
        with open(result_file, "r", encoding="utf-8") as file:
            payload = json.load(file)
        rewards = np.asarray(payload[key]["rewards"], dtype=float)
        run_arrays.append(rewards)
    if not run_arrays:
        raise FileNotFoundError(f"No runs found for {subdir} in {MULTISEED_DIR}")
    return run_arrays


def aggregate_smoothed_runs(run_arrays: List[np.ndarray], window: int = 50) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    smoothed = [moving_average(run, window=window) for run in run_arrays]
    min_len = min(arr.size for arr in smoothed)
    clipped = np.stack([arr[:min_len] for arr in smoothed], axis=0)
    mean = np.mean(clipped, axis=0)
    std = np.std(clipped, axis=0)
    x = np.arange(1, min_len + 1)
    if min(run.size for run in run_arrays) >= window:
        x = np.arange(window, window + min_len)
    return x, mean, std


def plot_multiseed_learning_curves(window: int = 50) -> Path:
    OUTPUT_FIG.parent.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-darkgrid")
    fig, ax = plt.subplots(figsize=(11.5, 6.5))

    for _, spec in ALGORITHMS.items():
        runs = load_runs(spec["subdir"], spec["filename"], spec["key"])
        x, mean, std = aggregate_smoothed_runs(runs, window=window)
        color = spec["color"]
        ax.plot(x, mean, label=spec["label"], color=color, linewidth=2.2)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.18)

    ax.set_title("VacuumCleaner-v2 Multi-Seed Training Curves", fontsize=14)
    ax.set_xlabel("Episode")
    ax.set_ylabel(f"Training Reward ({window}-episode moving average)")
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.35)

    plt.tight_layout()
    plt.savefig(OUTPUT_FIG, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return OUTPUT_FIG


if __name__ == "__main__":
    output = plot_multiseed_learning_curves(window=50)
    print(f"[OK] Saved multi-seed learning-curve figure to {output}")
