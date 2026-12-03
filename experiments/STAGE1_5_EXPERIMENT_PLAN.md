# Stage 1.5: gradual stochastic and dynamic transition

## Baseline claim

The accepted Stage 1 result is 9/10 successful final deterministic policies on
the fixed 7x7 map. This is reported as 90% seed-level convergence, not 10/10.
Only the last trained model is evaluated; no checkpoint selection is allowed.

## Controls retained from Stage 1

- Actor and critic: separate 14-128-128-7 and 14-128-128-1 Tanh networks.
- PPO: n_steps 256, batch 256, four epochs, gamma .995, lambda .95,
  clip .1, target KL .01 and max gradient norm .5.
- Learning rate: linear 1e-4 to 1e-6 through the final update.
- Entropy coefficient: linear .03 to .003 through the final update.
- Reward: remaining dirt, alpha_global 20, Stay cost 1, blocked move .5,
  away-Charge penalty 2.
- Fixed initial map 2026, last model only, no early stopping or frozen tail.
- 4x4 uses horizon 500 and 3M transitions. 7x7 uses horizon 2000 and 10M.

## Seed protocol

- Tuning seeds: 10, 11 and 12.
- Final reporting seeds: 0 through 9, used only after a configuration is locked.
- Each stochastic final policy is evaluated over 100 fixed transition seeds for
  both argmax actions and sampled actions.

## Phase A: movement stochasticity only

All dirt, cleaning and energy dynamics remain identical to Stage 1. Valid moves
succeed with probability p; failed moves leave the robot in place.

| Candidate | Move success p | Failure probability |
|---|---:|---:|
| A0 control | 1.00 | 0% |
| A1 mild | .98 | 2% |
| A2 medium | .95 | 5% |
| A3 strong | .90 | 10% |

Screen A1-A3 on 4x4 with tuning seeds 10-12. Select the strongest candidate
whose last model has at least 95% argmax success over transition seeds, at least
95% depletion-free episodes, and no degradation in the final 20% of training.
Validate the selected p on training seeds 0-9 before changing dirt dynamics.

## Phase B: dynamic dirt only

Keep the selected movement p fixed. Cleaning amount and energy remain
deterministic. Each cleanable cell independently receives a continuous increment
with the declared probability after every transition. No hidden post-clean
cooldown is used.

| Candidate | Event probability | Increment | Mean base increment/cell/step |
|---|---:|---:|---:|
| B0 control | 0 | 0 | 0 |
| B1 mild | .005 | U(0,.02) | .00005 |
| B2 medium | .01 | U(0,.05) | .00025 |
| B3 strong | .02 | U(0,.05) | .00050 |

The increment is multiplied by the existing category weights (1, .6, .3, 0)
and capped at Dmax=3. Screen B1-B3 on 4x4 with tuning seeds 10-12, then validate
the selected level on seeds 0-9. The old Stage 2 setting p=.05 and U(0,.10)
has mean base intensity .0025 and is reserved as a later stress test because it
is 5x stronger than B3 and 50x stronger than B1.

## Phase C: remaining stochastic dynamics

Only after Phases A and B are locked, introduce one group at a time:

1. Energy noise: move U(.9,1.1), clean U(1.8,2.2), Stay U(.08,.12),
   charge U(4.5,5.5).
2. Full energy noise: move U(.8,1.2), clean U(1.6,2.4), Stay U(.05,.15),
   charge U(4,6).
3. Cleaning noise: U(.9,1.1), followed by the full U(.8,1.2) stress level.

Do not change the reward law or PPO settings during these dynamics ablations.

## Metrics and selection

For static-dirt Phases A and C, primary metrics are all-dirt-cleaned rate,
depletion-free success and the final learning-curve plateau. For dynamic Phase B,
exact all-clean success is not primary because dirt reappears. Report mean
normalized dirt over the episode, near-clean cell fraction, depletion rate per
1000 steps, reward, and action counts.

Learning-curve artifacts contain only per-episode total reward and its rolling
mean. Diagnostic evaluation summaries are stored separately. No evaluation
metric selects a checkpoint; it selects a configuration before the final
multi-seed experiment.
