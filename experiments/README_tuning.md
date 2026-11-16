# Current rerun settings

Latest dynamic notebook default: tuning-3 environment/reward settings with **10M
transitions**, horizon 2000, alpha_global 10, remaining-dirt reward, seed 123.
This starts fresh training, not a continuation from the downloaded 5M checkpoint.
The historical `--tuning 1..5` presets below still use 5M; the notebook footer uses
explicit flags to avoid silently overriding the 10M budget.

Static `kaggle_100_nondyn_deter_diskret.py`: 4x4, horizon 500, 2M transitions.
Terminated is always false; only the horizon truncates the episode. Evaluation
runs every episode through the full horizon, including initially clean maps.
Success means zero final dirt. Mean steps now equals horizon, not time to clean.
Earlier 100/100 results used termination on all-clean and are historical evidence
for that earlier task. The new continuing task requires retraining.

Dynamic `kaggle.py` has five selectable presets:

| --tuning | Global reward formula | Horizon | Budget | alpha_global |
|---|---|---:|---:|---:|
| 1 | discounted / progress | 1000 | 5M | 10 |
| 2 | average / remaining | 1000 | 5M | 10 |
| 3 | average / remaining | 2000 | 5M | 10 |
| 4 | average / remaining | 2000 | 5M | 15 |
| 5 | average / remaining | 2000 | 5M | 20 |

All are 7x7, no memory or masks, Stay -1, move success .9 and base dirt
growth U(0,.02). PPO uses gamma .995 in every preset: average selects the reward
formula, not an average-reward optimizer. Improvements are hypotheses to evaluate.

Paste the entire script into Kaggle with the pip installation above it. Change
`'--tuning','3'` in the final main call to the desired preset 1–5. Each Save Version
runs ONE preset. Timestamped output names include preset and training seed.
Use validation results to compare tuning runs; `--skip-test` reserves final tests.
Download the whole run folder for the viewer, including manifest and snapshot.
