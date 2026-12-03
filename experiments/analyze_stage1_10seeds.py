import csv
import json
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser()
parser.add_argument("--grid", type=int, choices=(4, 7), default=4)
GRID = parser.parse_args().grid
OUT = ROOT / "experiments" / "reports" / f"stage1_{GRID}x{GRID}_10seed_analysis"


def run_dirs():
    if GRID == 4:
        yield ROOT / "experiments/logs/kaggle/stage1_4x4_seed0_remaining_refined_v1/stage1/4x4/map2026_seed0_h500_3m_remaining_refined"
        for seed in range(1, 5):
            yield ROOT / f"experiments/logs/kaggle/stage1_4x4_seed{seed}_remaining_refined_v1/stage1/4x4/map2026_seed{seed}_h500_3m_remaining_refined"
        for version in range(1, 6):
            yield ROOT / f"experiments/logs/kaggle/stage1_4x4_seed5_kernel_v{version}/stage1/4x4/map2026_seed5_h500_3m_remaining_refined"
    else:
        for seed in range(10):
            yield ROOT / f"experiments/logs/kaggle/stage1_7x7_seed{seed}_explorefix_10m_v1/stage1/7x7/map2026_seed{seed}_h2000_10m_explorefix_a20_stay1"


def read_csv(path):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


OUT.mkdir(parents=True, exist_ok=True)
summaries = []
curves = {}

for path in run_dirs():
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    results = json.loads((path / "results.json").read_text(encoding="utf-8"))
    analysis = json.loads((path / "analysis/analysis.json").read_text(encoding="utf-8"))
    seed = int(manifest["arguments"]["seed"])
    policy = read_csv(path / "policy_eval.csv")
    i = len(policy) - 1
    while i >= 0 and float(policy[i]["success_rate"]) == 1.0:
        i -= 1
    suffix = policy[i + 1:]
    training = read_csv(path / "learning_curve.csv")
    reward = np.array([float(row["total_reward"]) for row in training])
    mean = np.array([float(row["mean_reward"]) for row in training])
    steps = np.array([int(row["timesteps"]) for row in training])
    curves[seed] = (steps, reward, mean)
    argmax = analysis["evaluation"]["argmax"]
    sampled = analysis["evaluation"]["sampled"]
    final_window = analysis["training_windows"][-1]
    summaries.append({
        "seed": seed,
        "source_folder_label": path.name,
        "actual_timesteps": int(results["actual_timesteps"]),
        "argmax_success_rate": float(argmax["success_rate"]),
        "argmax_reward": float(argmax["mean_reward"]),
        "argmax_final_dirt": float(argmax["mean_final_dirt"]),
        "argmax_depletions": float(argmax["mean_depletions"]),
        "sampled_success_rate": float(sampled["success_rate"]),
        "sampled_reward_mean": float(sampled["mean_reward"]),
        "sampled_reward_std": float(sampled["reward_std"]),
        "sampled_depletions": float(sampled["mean_depletions"]),
        "sampled_depletion_free_success_rate": float(sampled["depletion_free_success_rate"]),
        "sampled_invalid_actions": float(sampled["mean_invalid_actions"]),
        "stable_success_start": int(suffix[0]["timesteps"]) if suffix else None,
        "stable_success_evals": len(suffix),
        "last_100_mean": float(analysis["last_100_mean"]),
        "last_100_std": float(analysis["last_100_std"]),
        "final_window_start": int(final_window["start"]),
        "final_window_mean": float(final_window["mean"]),
        "final_window_std": float(final_window["std"]),
        "model_sha256": analysis["model_sha256"],
    })

summaries.sort(key=lambda row: row["seed"])
if [row["seed"] for row in summaries] != list(range(10)):
    raise RuntimeError("Expected exactly training seeds 0 through 9")

with (OUT / "per_seed_summary.csv").open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
    writer.writeheader()
    writer.writerows(summaries)

sampled_sr = np.array([row["sampled_success_rate"] for row in summaries])
last_means = np.array([row["last_100_mean"] for row in summaries])
stable_starts = [row["stable_success_start"] for row in summaries]
valid_stable_starts = [value for value in stable_starts if value is not None]
aggregate = {
    "training_seeds": list(range(10)),
    "all_final_argmax_success": all(row["argmax_success_rate"] == 1.0 for row in summaries),
    "all_final_argmax_zero_dirt": all(row["argmax_final_dirt"] == 0.0 for row in summaries),
    "all_final_argmax_zero_depletions": all(row["argmax_depletions"] == 0.0 for row in summaries),
    "all_last_10_argmax_evals_success": all(row["stable_success_evals"] >= 10 for row in summaries),
    "sampled_success_rate_mean": float(sampled_sr.mean()),
    "sampled_success_rate_std": float(sampled_sr.std()),
    "sampled_success_rate_min": float(sampled_sr.min()),
    "sampled_success_rate_max": float(sampled_sr.max()),
    "sampled_100_percent_seed_count": int(np.sum(sampled_sr == 1.0)),
    "last_100_mean_across_seeds": float(last_means.mean()),
    "last_100_mean_std_across_seeds": float(last_means.std()),
    "stable_success_seed_count": len(valid_stable_starts),
    "latest_stable_success_start": int(max(valid_stable_starts)) if valid_stable_starts else None,
    "earliest_stable_success_start": int(min(valid_stable_starts)) if valid_stable_starts else None,
    "per_seed": summaries,
    "interpretation": (
        f"The deterministic last policy succeeds on the fixed map for "
        f"{sum(row['argmax_success_rate'] == 1.0 for row in summaries)}/10 training seeds. "
        "Sampled evaluation measures action-sampling robustness on that same map, not map generalization."
    ),
}
(OUT / "aggregate_summary.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")

fig, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True, sharex=True)
colors = plt.cm.tab10(np.linspace(0, 1, 10))
for seed in range(10):
    steps, reward, mean = curves[seed]
    axes[0].plot(steps, reward, color=colors[seed], alpha=0.05, linewidth=0.45)
    axes[1].plot(steps, mean, color=colors[seed], alpha=0.8, linewidth=1.1, label=f"seed {seed}")
axes[0].set(title="Total reward per training episode (all seeds)", ylabel="Episode reward")
axes[1].set(title="Moving mean of last 100 completed episodes", xlabel="Training transitions", ylabel="Mean reward")
for ax in axes:
    ax.grid(alpha=0.2)
axes[1].legend(ncol=5, fontsize=8, loc="lower right")
fig.suptitle(f"Stage 1 static {GRID}x{GRID} — fixed map 2026 — final configuration — 10 training seeds")
fig.savefig(OUT / "learning_curves_10seeds.png", dpi=170)
plt.close(fig)

print(json.dumps({key: value for key, value in aggregate.items() if key != "per_seed"}, indent=2))
