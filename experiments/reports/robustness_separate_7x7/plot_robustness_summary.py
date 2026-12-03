import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
summary = json.loads((ROOT / "summary.json").read_text())

keys = ["baseline", "dirt_only", "obstacles_only", "dock_only"]
labels = ["Baseline", "Dirt berubah", "Obstacle berubah", "Dock berubah"]
colors = ["#64748b", "#2563eb", "#f59e0b", "#dc2626"]

normalized_dirt = [summary[key]["normalized_dirt"] * 100 for key in keys]
near_clean = [summary[key]["near_clean"] * 100 for key in keys]
coverage = [summary[key]["coverage"] * 100 for key in keys]

plt.rcParams.update({"font.size": 11, "axes.titleweight": "bold"})
fig, axes = plt.subplots(1, 2, figsize=(14, 6.8), dpi=160)
fig.suptitle(
    "Robustness Last Policy PPO Stage 2 — Grid 7×7",
    fontsize=17,
    fontweight="bold",
    y=0.98,
)
fig.text(
    0.5,
    0.93,
    "Evaluasi zero-shot: hanya satu komponen lingkungan diubah, tanpa retraining",
    ha="center",
    color="#475569",
)

x = np.arange(len(labels))
bars = axes[0].bar(x, normalized_dirt, color=colors, width=0.64)
axes[0].set_title("Sisa kotoran ternormalisasi (lebih rendah lebih baik)")
axes[0].set_ylabel("Normalized dirt (%)")
axes[0].set_xticks(x, labels, rotation=15, ha="right")
axes[0].set_ylim(0, 19)
axes[0].grid(axis="y", alpha=0.2)
axes[0].spines[["top", "right"]].set_visible(False)
for bar, value in zip(bars, normalized_dirt):
    axes[0].text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.45,
        f"{value:.2f}%".replace(".", ","),
        ha="center",
        va="bottom",
        fontweight="bold",
    )

width = 0.34
bars_near = axes[1].bar(
    x - width / 2, near_clean, width, label="Near-clean", color="#16a34a"
)
bars_cov = axes[1].bar(
    x + width / 2, coverage, width, label="Coverage", color="#7c3aed"
)
axes[1].set_title("Kebersihan dan eksplorasi (lebih tinggi lebih baik)")
axes[1].set_ylabel("Persentase (%)")
axes[1].set_xticks(x, labels, rotation=15, ha="right")
axes[1].set_ylim(0, 105)
axes[1].grid(axis="y", alpha=0.2)
axes[1].spines[["top", "right"]].set_visible(False)
axes[1].legend(frameon=False, loc="lower left")
for collection in (bars_near, bars_cov):
    for bar in collection:
        value = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            value + 1.2,
            f"{value:.1f}".replace(".", ","),
            ha="center",
            va="bottom",
            fontsize=9,
        )

fig.text(
    0.5,
    0.025,
    "10 training seeds • baseline: 200 episode • setiap perubahan: 1.000 episode (5 layout × 20 episode × 10 model)",
    ha="center",
    color="#475569",
    fontsize=10,
)
fig.tight_layout(rect=(0.02, 0.07, 0.98, 0.90))
fig.savefig(ROOT / "robustness_summary_7x7.png", bbox_inches="tight", facecolor="white")
