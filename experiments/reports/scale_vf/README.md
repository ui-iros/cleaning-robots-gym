# Matched reward scale × value-loss coefficient

Four diagnostic continuations from the same saved 4M visited checkpoint (5 dirt on initial argmax evaluation). One training seed, 1. This is the existing 23-feature diagnostic branch, not the 14-feature final paper configuration.

| Reward scale | Value-loss coefficient | Notebook |
|---|---|---|
| 0.01 | 0.5 | chevin77/s1-50-scale0p01-vf0p5-s1 |
| 0.01 | 0.05 | chevin77/s1-50-scale0p01-vf0p05-s1 |
| 0.001 | 0.5 | chevin77/s1-50-scale0p001-vf0p5-s1 |
| 0.001 | 0.05 | chevin77/s1-50-scale0p001-vf0p05-s1 |

All runs: 2M additional transitions, horizon 10k, 8 environments, checkpoint/evaluation every 250k, old-parameter LR 3e-7→3e-8, visited-column LR 1e-5→1e-6, entropy 0.01→0.001, one PPO epoch, rollout 256/environment, minibatch 256, gamma and GAE 0.995. Parent and fresh Adam initialization identical. Replay off. No forced actions, Stay cost or extra blocked-move penalty. Reward formula, alpha, energy, observations and map unchanged.

For scale 0.001, the critic output layer weight and bias are multiplied by 0.1 before optimizer initialization. Actor weights are unchanged. The value target and critic prediction consequently use the same new units. Preflight checks actor output preservation, correct critic rescaling, actual vf_coef, 64-step training and gradient logging in each variant.

Evaluate last models from normal full-battery reset, including extended horizons. Use checkpoints to diagnose route drift, not select a best checkpoint as the main result. Compare remaining dirt, depletion, action patterns, actor/critic gradient norms, shared clipping factor, critic diagnostics and KL. Reward curves retain original environment units, allowing matched comparison.

Hypothesis: reduce critic domination of shared gradient clipping. A better clip factor alone does not establish better cleaning or convergence. No guaranteed zero-dirt outcome; assess paired variants before further tuning. `batch.json` records exact parent hash and paths; `preflight.json` records local checks.
