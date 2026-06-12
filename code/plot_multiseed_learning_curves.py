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
        "reference": "Mnih et al., 2013",
        "color": "#1f77b4",
    },
    "TRPO": {
        "subdir": "trpo",
        "filename": "trpo_v2_results.json",
        "key": "TRPO",
        "label": "TRPO",
        "reference": "Schulman et al., 2015",
        "color": "#17becf",
    },
    "PPO": {
        "subdir": "ppo",
        "filename": "ppo_v2_results.json",
        "key": "PPO",
        "label": "PPO",
        "reference": "Schulman et al., 2017",
        "color": "#9467bd",
    },
    "A2C": {
        "subdir": "a2c",
        "filename": "a2c_v2_results.json",
        "key": "A2C",
        "label": "A2C",
        "reference": "Mnih et al., 2016",
        "color": "#8c564b",
    },
    "SAC": {
        "subdir": "sac",
        "filename": "sac_v2_results.json",
        "key": "SAC",
        "label": "SAC",
        "reference": "Haarnoja et al., 2018",
        "color": "#2ca02c",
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
    fig, ax = plt.subplots(figsize=(12.5, 8.0))

    dqn_spec = ALGORITHMS["DQN"]
    dqn_runs = load_runs(dqn_spec["subdir"], dqn_spec["filename"], dqn_spec["key"])
    dqn_x, _, _ = aggregate_smoothed_runs(dqn_runs, window=window)
    episode_limit = int(dqn_x[-1])

    for _, spec in ALGORITHMS.items():
        try:
            runs = load_runs(spec["subdir"], spec["filename"], spec["key"])
        except FileNotFoundError:
            continue
        x, mean, std = aggregate_smoothed_runs(runs, window=window)
        keep = x <= episode_limit
        x = x[keep]
        mean = mean[keep]
        std = std[keep]
        color = spec["color"]
        ax.plot(x, mean, label=f"{spec['label']}\n{spec['reference']}", color=color, linewidth=2.2)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.18)

    if not ax.lines:
        raise FileNotFoundError(f"No multi-seed runs found in {MULTISEED_DIR}")

    ax.set_xlabel("Episode", fontsize=24, fontweight="bold", labelpad=10)
    ax.set_ylabel(f"Training Reward\n({window}-episode moving avg.)", fontsize=24, fontweight="bold", labelpad=12)
    ax.set_xlim(0, episode_limit)
    ax.tick_params(axis="both", labelsize=19)
    for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
        tick_label.set_fontweight("bold")
    legend = ax.legend(frameon=True, fontsize=15, loc="lower right", labelspacing=0.65)
    for text in legend.get_texts():
        text.set_fontweight("bold")
    ax.grid(True, alpha=0.35)

    fig.subplots_adjust(left=0.22, right=0.98, bottom=0.16, top=0.98)
    plt.savefig(OUTPUT_FIG, dpi=180)
    plt.close(fig)
    return OUTPUT_FIG


if __name__ == "__main__":
    output = plot_multiseed_learning_curves(window=50)
    print(f"[OK] Saved multi-seed learning-curve figure to {output}")
