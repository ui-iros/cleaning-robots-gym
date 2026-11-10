# Experiment scripts

This directory contains the current PPO pipeline and the retained algorithm
baselines for the later multi-algorithm comparison.

## Canonical files

- `common/paper_config.py`: single source of truth for paper-style settings.
- `common/reward_tuning.py`: explicitly named exploratory reward profiles.
- `common/metrics.py`: training history, metrics, and plots.
- `experiments/run_ppo.py`: the PPO training entry point for any grid size.
- `evaluation/diagnose_policy_behavior.py`: optional post-run diagnostics.
- `tools/record_video.py`: optional rollout/video utility.
- `ppo.py`, `a2c.py`, `dqn.py`, `sac.py`, `trpo.py`: retained comparison
  baselines.
- `train.py`, `train_multiseed.py`: retained generic training entry points.
- `aggregate_results.py`, `plot_*.py`, `compare_policy_quality.py`: retained
  comparison analysis utilities.

The multi-algorithm scripts remain available but are not part of the current
PPO tuning run. Mixed-grid and safety-shield experiments remain separate from
the paper baseline.

## Baseline command

Run from the repository root:

```powershell
.\\.venv\\Scripts\\python.exe scripts\\experiments\\run_ppo.py 500000 12345 0.003 nondyn 0 cpu 4
```

Arguments are `timesteps`, `seed`, `entropy coefficient`, `mode`, and dirt
rate scale. The baseline is fixed 7x7, deterministic movement, no dirt
dynamics, and PPO on CPU.

## Paper-current reward

The base reward contains only `move_cost` for movement. There are no
`c_step`, `c_slip`, `c_idle`, or `c_bump` terms. The action space is now
`N, S, E, W, Clean, Charge`; `Stay` has been removed. Extra
exploration or battery-shaping terms are optional overrides and must be
reported separately from the baseline.

## Outputs and viewer

Each run writes a new folder under `logs/ppo/` containing the checkpoint,
`results.json`, training history, and a PNG training/evaluation figure.

```powershell
.\\.venv\\Scripts\\python.exe -m cleaning_robots_gym --viewer
```
