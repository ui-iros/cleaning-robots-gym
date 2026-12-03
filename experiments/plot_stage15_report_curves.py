from pathlib import Path
import csv
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
KAGGLE = ROOT / 'logs' / 'kaggle'
OUT = ROOT / 'reports' / 'stage15'
OUT.mkdir(parents=True, exist_ok=True)


def load(run_dir):
    path = next(run_dir.rglob('learning_curve.csv'))
    with path.open(encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    return ([int(row['timesteps']) for row in rows],
            [float(row['total_reward']) for row in rows],
            [float(row['mean_reward']) for row in rows])


def plot(groups, colors, output, title, note):
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                             constrained_layout=True)
    labelled = set()
    for label, run_dir in groups:
        x, total, mean = load(run_dir)
        color = colors[label]
        axes[0].plot(x, total, color=color, alpha=.10, linewidth=.35)
        axes[1].plot(x, mean, color=color, alpha=.72, linewidth=1.0,
                     label=label if label not in labelled else None)
        labelled.add(label)
    axes[0].set_ylabel('Episode total reward')
    axes[1].set_ylabel('Mean reward (last 100)')
    axes[1].set_xlabel('Training transitions')
    axes[0].set_title(title)
    axes[1].legend(ncol=len(colors), loc='lower right')
    for axis in axes:
        axis.grid(alpha=.2)
        axis.ticklabel_format(style='sci', axis='x', scilimits=(6, 6))
    fig.text(.01, .005, note, fontsize=8)
    fig.savefig(output, dpi=180)
    plt.close(fig)


phase_a = []
for p in ('098', '095'):
    for seed in range(10, 13):
        phase_a.append((f'p={int(p)/100:.2f}',
                        KAGGLE / f'stage15-4x4-p{p}-seed{seed}-3m_v1'))
for seed in range(10, 13):
    budget = '5m' if seed == 10 else '3m'
    phase_a.append(('p=0.90', KAGGLE / f'stage15-4x4-p090-seed{seed}-{budget}_v1'))
plot(phase_a,
     {'p=0.98': '#2f6b9a', 'p=0.95': '#e28e2c', 'p=0.90': '#3b9d63'},
     OUT / 'stage15_phase_a_learning_curves.png',
     'Stage 1.5 Phase A: movement stochasticity, tuning seeds 10-12',
     'Seed 10 at p=0.90 was extended to 5M; all other displayed runs used 3M transitions.')

phase_b = []
for level in ('b1', 'b2', 'b3'):
    for seed in range(10, 13):
        phase_b.append((level.upper(),
                        KAGGLE / f'stage15b-4x4-{level}-seed{seed}-5m_v1'))
plot(phase_b,
     {'B1': '#2f6b9a', 'B2': '#3b9d63', 'B3': '#c44e52'},
     OUT / 'stage15_phase_b_learning_curves.png',
     'Stage 1.5 Phase B: dynamic dirt, tuning seeds 10-12',
     'All displayed runs used p_move=0.90, horizon 500, 5M transitions, and the last model only.')
