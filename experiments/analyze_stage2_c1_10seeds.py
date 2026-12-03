from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
KAGGLE = ROOT / 'logs' / 'kaggle'
OUT = ROOT / 'reports' / 'stage2_c1_4x4_10seed'
OUT.mkdir(parents=True, exist_ok=True)

rows = []
curves = []
for seed in range(10):
    run = KAGGLE / f'stage2-4x4-c1-energy-mild-seed{seed}-5m_v1'
    result_path = next(run.rglob('results.json'))
    eval_path = next(run.rglob('final_argmax_eval.csv'))
    policy_path = next(run.rglob('policy_eval.csv'))
    curve_path = next(run.rglob('learning_curve.csv'))
    result = json.loads(result_path.read_text(encoding='utf-8'))
    final_eval = list(csv.DictReader(eval_path.open(encoding='utf-8')))
    policy = list(csv.DictReader(policy_path.open(encoding='utf-8')))
    curve = list(csv.DictReader(curve_path.open(encoding='utf-8')))
    tail = policy[-10:]
    invalid = np.mean([float(row['invalid_actions']) for row in final_eval])
    rows.append({
        'seed': seed,
        'final_argmax_reward': result['final_argmax']['mean_reward'],
        'mean_normalized_dirt': result['final_argmax']['mean_normalized_dirt'],
        'mean_near_clean_fraction': result['final_argmax']['mean_near_clean_cell_fraction'],
        'mean_final_dirt': result['final_argmax']['mean_final_dirt'],
        'mean_depletions': result['final_argmax']['mean_depletions'],
        'mean_invalid_actions': invalid,
        'final_train_mean': result['final_train_mean'],
        'tail_eval_reward_min': min(float(row['total_reward']) for row in tail),
        'tail_eval_reward_max': max(float(row['total_reward']) for row in tail),
        'tail_eval_dirt_min': min(float(row['mean_normalized_dirt']) for row in tail),
        'tail_eval_dirt_max': max(float(row['mean_normalized_dirt']) for row in tail),
        'training_minutes': result['training_seconds'] / 60,
    })
    curves.append((
        seed,
        np.array([int(row['timesteps']) for row in curve]),
        np.array([float(row['total_reward']) for row in curve]),
        np.array([float(row['mean_reward']) for row in curve]),
    ))

with (OUT / 'per_seed_summary.csv').open('w', newline='', encoding='utf-8') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

def stats(key):
    values = np.array([row[key] for row in rows], dtype=float)
    return {'mean': float(values.mean()), 'sd': float(values.std(ddof=1)),
            'min': float(values.min()), 'max': float(values.max())}

summary = {
    'seeds': list(range(10)),
    'final_argmax_reward': stats('final_argmax_reward'),
    'mean_normalized_dirt': stats('mean_normalized_dirt'),
    'mean_near_clean_fraction': stats('mean_near_clean_fraction'),
    'mean_final_dirt': stats('mean_final_dirt'),
    'mean_depletions': stats('mean_depletions'),
    'mean_invalid_actions': stats('mean_invalid_actions'),
    'stable_final_policy_count': sum(
        row['mean_depletions'] == 0
        and row['mean_invalid_actions'] == 0
        and row['tail_eval_dirt_max'] - row['tail_eval_dirt_min'] < .001
        for row in rows
    ),
}
(OUT / 'aggregate_summary.json').write_text(
    json.dumps(summary, indent=2), encoding='utf-8')

fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                         constrained_layout=True)
colors = plt.cm.tab10(np.linspace(0, 1, 10))
for (seed, x, total, mean), color in zip(curves, colors):
    axes[0].plot(x, total, color=color, alpha=.10, linewidth=.35)
    axes[1].plot(x, mean, color=color, alpha=.85, linewidth=1.0,
                 label=f'Seed {seed}')
axes[0].set_title('Stage 2 C1 4 x 4: ten training seeds')
axes[0].set_ylabel('Episode total reward')
axes[1].set_ylabel('Mean reward (last 100)')
axes[1].set_xlabel('Training transitions')
axes[1].legend(ncol=5, fontsize=8, loc='lower right')
for axis in axes:
    axis.grid(alpha=.2)
    axis.ticklabel_format(style='sci', axis='x', scilimits=(6, 6))
fig.savefig(OUT / 'stage2_c1_4x4_10seed_learning_curves.png', dpi=180)
plt.close(fig)
