# Entropy-decay multi-seed diagnosis

Five seeds used the same P5 parent and entropy `0.01 -> 0.001`, with the original learning-rate schedule `3e-6 -> 3e-7`. Every seed reached approximately 25–26 dirt at some evaluation point. The last model then diverged on four seeds:

| seed | best evaluation dirt | final 10k dirt | final 30k dirt |
|---:|---:|---:|---:|
| 1 | 25 | 120 | 103 |
| 2 | 26 | 144 | 126 |
| 3 | 26 | 74 | 58 |
| 4 | 26 | 120 | 106 |
| 5 | 11 | 11 | 4 |

The common pattern means initial learning is possible, but the last PPO updates do not preserve the useful route. Seed 5 is a lucky stable trajectory, not evidence of robust convergence. The correct comparison for future runs must record both best checkpoint and last model; the protocol can still report last model, but checkpoint selection is essential for diagnosis.

The first coverage-observation batch (seeds 6–10) failed before training/evaluation because the new 15-feature observation was fed to an evaluation policy path expecting the old 14-feature tensor: `mat1 and mat2 shapes cannot be multiplied (10x14 and 15x128)`. It is a packaging/evaluation bug, not a modeling result. These error logs are retained locally.

Recommended tuning before another seed batch: lower the learning rate from the start (`1e-6 -> 1e-7` or `3e-7` constant), keep entropy decay, and evaluate every 0.5M checkpoint. The goal is to test whether late drift disappears. Do not interpret the five-seed batch as robust success; report the median and the last-model failure rate.
