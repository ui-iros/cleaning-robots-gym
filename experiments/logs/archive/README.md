# Experiment log index

## Memory benchmark (not the no-memory target)

`memory/stage1_static_discrete_deterministic/{4x4,7x7}/<run-name>/`

Verified on 15 November 2026: both grids achieved 200/200 independent test
successes using the sampled policy. Evidence is in each grid's
`verified_200ep_seed123_memory_masked/` directory. `verified_summary.json` at the
stage root summarizes the results and saved-model hyperparameters. See
`../README_stage1.md` for reproduction commands and the separate argmax results.

- Static integer dirt 0..3; deterministic transitions; fixed grid/obstacles.
- Heavy dirt distribution [0.45, 0.25, 0.20, 0.10] for BOTH grids by default.
- Episodic task: success iff every cleanable cell has dirt zero by the horizon.
- MaskablePPO; valid-action masks; persistent local-sensing memory by default.
- Sampling policy is allowed in a deterministic environment. Argmax is reported separately.
- Battery-depletion relocation remains enabled, with zero battery after relocation.
  Cleaning success and depletion-free success are separate metrics.
- Stay remains available and has a negative reward.

Run names are immutable: the launcher refuses to overwrite an existing directory.
Each run includes its exact source snapshot/hash, configuration, library versions,
seed lists, training monitors, validation history, and best/last checkpoints.
Training uses fixed validation seeds 90000 onward. Final test seeds start at
1000000, disjoint from validation. Pilot runs use `--skip-test`.

`100% SR` means all episodes in the specified finite evaluation set succeeded;
it does not claim universal success for every possible dirt map or training seed.
Do not select between best/last or sampling/argmax using the final test set:
the primary checkpoint is validation-selected `best_model`, mode `sampled`.

## No-memory static benchmark

`no_memory/stage1_static_discrete_deterministic/{4x4,7x7}/<run-name>/` is the new
local-only PPO benchmark. No 100% SR result has been established. The script name
`kaggle_100_nondyn_deter_diskret.py` denotes the goal only. See
`../README_static_no_memory.md`.

## Dynamic continuous stage

`stage2_dynamic_stochastic_continuous/4x4/<run-name>/` is produced by the new
`experiments/kaggle.py`: ordinary PPO, local observation without memory or masks,
dynamic continuous dirt and stochastic transitions. Defaults: horizon 500 and
2M transitions. See `../README_dynamic.md` for configuration and evaluation.
`smoke_only_4096steps_h32/` verifies execution only; it is not a performance result.
This continuing task selects checkpoints by sustained cleanliness, not static SR.

## Archived evidence (not current benchmark results)

`archive/2026-11-15_pre_fix/legacy_config_runs/`: former `main/` runs,
preserved as legacy configuration experiments, excluded from the current claim.

`archive/2026-11-15_pre_fix/pre_fix_kaggle_evaluation_and_config_issues/`:
former `kaggle/` runs including `baseline_paper`, `tuned`, and memory trials.
These are not all corrupt data: they used the earlier task/reward/observation
configuration and have known evaluation/logging limitations. Keep them for audit,
not as proof of success for the new benchmark.

`archive/2026-11-15_pre_fix/*_before_fix.py`: exact scripts before this change.
Other existing files in `archive/` are older archived material, retained intact.

## Research sequence

1. 4x4 static, discrete dirt, deterministic transitions: verify all-clean SR.
2. 7x7 same conditions: verify all-clean SR.
3. 4x4 dynamic, continuous dirt, stochastic transitions: NOT run here.
4. 7x7 dynamic, continuous dirt, stochastic transitions: NOT run here.

Dynamic continuing tasks require their own success/cleanliness definition; do not
silently reuse the episodic static benchmark or its early-termination rule.
