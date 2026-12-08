# 7×7 best-50 transfer results

All nine 7×7 kernels completed. The separate 50×50 central-dock ablation also
completed. These runs are diagnostic only; they are not valid final benchmark
results because the transferred policy and the 7×7 battery semantics are
incompatible.

## Stage 1 static

All five seeds produced the same deterministic evaluation outcome:

| Seeds | Final dirt | Never visited | Depletions (trace) | Charge actions |
|---|---:|---:|---:|---:|
| 0, 1, 2, 3, 4 | 5 | 2 | 432 | 0 |

The aggregate `results.json` reports 1,932 depletions and final dirt 5. The
policy cleans a short initial route, reaches low battery, and repeatedly
depletes without selecting Charge. This is a transfer mismatch: the parent was
trained with 50×50 energy costs (`move=.005`, `clean=.01`) and did not learn a
charging policy, while the 7×7 transfer used benchmark-scale costs
(`move=1`, `clean=2`, `stay=.1`, `charge=5`).

## Stage 2 dynamic

All four seeds produced the same final deterministic policy:

| Seeds | Mean final dirt | Success | Depletions | Dominant action |
|---|---:|---:|---:|---|
| 0, 1, 2, 3 | 46.40 | 0/100 | 0 | Charge (100% of argmax actions) |

The policy collapses to Charge at the dock. The combination of `alpha_global=40`,
reward scale `.01`, low learning rate, and a fresh dynamic task does not learn
useful movement/cleaning. This is an optimizer/reward-transfer failure, not
evidence that Stage 2 itself is impossible.

## Central-dock ablation

The 50×50 run with dock `(25,25)` completed with **319 dirt remaining** and 210
never-visited cells, versus 15 dirt for the corner-dock seed-2 comparator. It
used the corner-dock parent policy, so changing the dock also changes the
meaning of the relative-dock observation. This is therefore not a clean causal
test of dock geometry; it shows that the existing parent is not invariant to a
dock relocation.

## Decision

Do not report these transferred 7×7 runs as benchmark performance. The next
valid 7×7 experiment must either:

1. keep the 50×50 environment energy costs when transferring the parent, or
2. train from scratch using the 7×7 battery costs and a 7×7-tuned optimizer.

For the paper benchmark, option 2 is the correct protocol. The 50×50 PPO
hyperparameters can be a starting ablation, but the parent checkpoint should
not be reused across a battery-semantic change.
