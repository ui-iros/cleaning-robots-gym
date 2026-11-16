# Memory variant: static discrete dirt, deterministic transitions

These results use persistent map memory and action masking. They DO NOT establish
100% success for the paper-local, no-memory task. For the new local-only runner,
see README_static_no_memory.md.

## Verified memory result (15 November 2026)

The validation-selected MaskablePPO policy reached **200/200 all-clean successes
on an independent test set for both 4x4 and 7x7**. The policy samples actions;
environment transitions are deterministic. This is one training seed (123), not
a claim about every training seed or every possible map. No planner or scripted
cleaning/return-to-dock policy is used.

| Metric | 4x4 | 7x7 |
|---|---:|---:|
| Training transitions actually collected | 150,000 | 400,000 |
| Maximum episode horizon | 500 | 2,000 |
| Expanded validation success | 256/256 | 256/256 |
| Independent test success, sampled policy | 200/200 | 200/200 |
| Mean remaining dirt | 0 | 0 |
| Mean steps to all-clean | 34.075 | 271.065 |
| Mean battery depletions per test episode | 0.02 | 0.06 |
| Success without any battery depletion | 99.5% | 94.5% |
| Independent test success, argmax policy | 99.5% | 41% |

The primary result is sampled `best_model`, specified before opening the test
set. Do not describe this as 100% for a deterministic policy or as 100%
depletion-free success. Best and last checkpoints happen to be identical in
these runs. Original pilot folders were renamed after verification; original
run-name arguments remain in the manifest as provenance.

Evidence:
- `logs/memory/stage1_static_discrete_deterministic/4x4/verified_200ep_seed123_memory_masked/`
- `logs/memory/stage1_static_discrete_deterministic/7x7/verified_200ep_seed123_memory_masked/`

Each directory contains `results.json`, per-episode `test_best_sampled.csv`,
`best_model.zip`, `best_checkpoint.json`, `validation_expanded_256.json`,
training monitors, and `source_snapshot.py`. The snapshot is the exact code used
to train. Subsequent launcher/evaluation refactoring did not change the learned
environment or policy weights.

## What changed

- A shared environment replaces the two drifting implementations. `kaggle_memory.py`
  is now only a launcher; choose `--observation local` for a controlled ablation.
- Success is exactly total dirt zero. The episode terminates on success, otherwise
  truncates at its horizon. This is an episodic benchmark, not the paper's
  continuing task. Dynamic dirt experiments must use a separate configuration.
- Both grids use heavy initial dirt probabilities `[.45,.25,.20,.10]`; `--dirt-profile
  light` is an explicitly named ablation, not an automatic 4x4 simplification.
- Dirt stays integer 0..3. Cleaning removes one unit. Reward is 5 per removed unit
  minus 0.1 cleaning cost, independent of the previous dirt level.
- Stay costs 1 and remains selectable. Movement costs .05; blocked movement adds
  2. Charging costs .05. Relocation costs 60. Invalid clean/charge adds 2.
- Exploration shaping: +.5 for a first visit and +.1 for a newly observed in-grid
  cell. These bonuses cannot be farmed by revisits. Completion gives +20.
- Battery remains 100; move consumes 1; clean consumes 2; charge adds 5.
  Depletion relocates to dock with zero battery and does not itself end the task.
- Invalid-action masks forbid blocked moves, empty-cell cleaning, full/away
  charging, and movement/cleaning without sufficient battery. They do not impose
  a route, target, safe-return reserve, or mandatory cleaning/charging decision.
- Observation: 14 local features plus four full-size persistent memory channels
  (known, observed obstacle, remembered dirt, visited). Unseen dirt is not exposed.
  4x4 has 78 features; 7x7 has 210. No TTL. Dock distance points toward dock and
  is scaled by grid dimensions. Reading observations has no side effects.
- PPO remains discounted (`gamma=.995`); the former ambiguous `average` label
  becomes optional `--reward-mode remaining`, which is a reward variant only.
- Validation uses fixed seeds. Training action fractions are accumulated directly
  from transition infos. Coverage counts visited cells with a matching denominator.
- Logs refuse overwrites, preserve source hashes/version information, and report
  sampled and argmax policy results independently.

## Reproduce on Kaggle

Dependency cell:

```python
!pip install -q stable-baselines3==2.9.2 sb3-contrib==2.9.2 gymnasium matplotlib
```

Upload `kaggle_100_memory.py` and run:

```python
!python kaggle_100_memory.py --grid 4 --run-name stage1_4x4_seed123
!python kaggle_100_memory.py --grid 7 --run-name stage1_7x7_seed123
```

The file can also run directly in a notebook cell: default grid is 7. Use a new
run name for every repeat. Old `--experiment ...average` flags are intentionally
not silently accepted; grid, observation, reward mode and dirt profile are explicit.

Verified training settings: CPU, one Torch thread, 8 environments, n_steps=256,
batch_size=256, 4 epochs, learning_rate=.0003, gamma=.995, gae_lambda=.95,
entropy coefficient=.03, clip_range=.2, max_grad_norm=.5, target_kl=.03,
MLP [128,128]. Maximum budgets: 500k for 4x4, 2M for 7x7. Stop after three
consecutive 100% sampled validations, every 50k transitions on 32 fixed episodes.
The early stop is a validation rule, never a final-test rule.

For tuning, reserve the final test:

```powershell
.\.venv\Scripts\python.exe experiments\kaggle_100_memory.py --grid 7 --run-name tuning02 --skip-test
.\.venv\Scripts\python.exe experiments\kaggle_100_memory.py --evaluate-run experiments\logs\memory\stage1_static_discrete_deterministic\7x7\tuning02
```

Final evaluation refuses to overwrite existing test evidence. Seeds 90000..90031
select checkpoints; expanded validation used 90000..90255; held-out test uses
1000000..1000199. Sampled evaluation uses Torch seed 4242 and a fixed ordered
batch of environment seeds. Changing the batch size/order changes the random
draw sequence, so record it rather than expecting identical trajectories.

## Validation and next stages

### Interactive verification and debugging

From the repository root:

```powershell
.\.venv\Scripts\python.exe experiments\viewer.py
.\.venv\Scripts\python.exe experiments\viewer.py --model "experiments\logs\memory\stage1_static_discrete_deterministic\7x7\verified_200ep_seed123_memory_masked\best_model.zip"
```

Without arguments, choose a ZIP using the file dialog. `--model` accepts best,
last or intermediate checkpoints; no grid argument is needed. Grid, horizon,
observation dimensions, memory and reward settings follow the saved run config.
The viewer locates `manifest.json` beside the ZIP or up to two folders above it
(for nested checkpoints). For a relocated ZIP use both
`--model "downloaded.zip" --run-dir "original-run-folder"`.
The **Load model** button switches checkpoints and refreshes the map and summary.

The current environment adapter supports the MaskablePPO episodic all-clean
snapshot format produced by `kaggle_100_memory.py`. It does not guess legacy configurations
from ZIP dimensions or folder names. A ZIP without sufficient metadata, or a
different runner such as a future dynamic experiment, produces an explicit error;
that runner needs a matching environment/debug adapter. A ZIP alone contains
policy weights, not enough information to recreate the environment's semantics.

Optional shortcuts for the existing verified runs remain available:

```powershell
.\.venv\Scripts\python.exe experiments\view_stage1.py --grid 7
.\.venv\Scripts\python.exe experiments\view_stage1.py --grid 4
```

The debugger lives entirely in `experiments/`: `viewer.py` is the general launcher,
`debug_viewer.py` the UI, and `stage1_debug.py` the rollout inspector. The old
`scripts/view_stage1.py` shortcut still forwards here. Use **Load model** to select
another run's `best_model.zip`, keeping `manifest.json` and `source_snapshot.py` beside it.

The separate presentation viewer retains its original rendering and controls,
without debug panels or dependencies on experiments. Open it with:

```powershell
.\.venv\Scripts\python.exe -m cleaning_robots_gym --viewer
```

Its implementation remains in `cleaning_robots_gym/viewer.py`; stage-1 inspection
and checkpoint summaries belong to the experiment debugger, not that viewer.

Stage-1 loads the exact saved environment after verifying its SHA-256 hash; it
does not approximate the training task using the legacy packaged environment.
Keep source snapshots/checkpoints from trusted local experiments.

- **Step / Back** executes or undoes a transition, including the policy RNG.
- **Inspect next** shows the current state's probabilities without consuming RNG.
- **Decision** shows pre-action input context, raw and masked probabilities,
  permitted actions, sampled action versus argmax, and visible dirty cells.
- **Observation** shows the exact before/after vectors and all four memory maps.
- **Reward** shows the actual reward decomposition and one-step counterfactual
  rewards for every action. These are not learned Q-values or causal explanations.
- **History** selects a previous decision for inspection. The grid stays at the
  current rollout state; use Back to actually rewind the simulation.
- **Model** shows the loaded checkpoint, best validation checkpoint, training
  budget versus actual transitions, completed episodes from all monitors, horizon,
  reward settings, PPO hyperparameters and recorded test results.
- Click a grid cell to inspect actual dirt versus remembered dirt and visibility.
  Agent memory view hides unseen cells. Full-grid display is analyst-only.
- Pause on skipping dirt in the current cell or after 50 steps without cleaning.
  Clean affects only the robot's own cell, not every dirty cell in its 3x3 view.
- Manual actions intentionally bypass masks and are marked manual in the trace.
- Export JSON preserves pre-action probabilities, observations, rewards, state,
  environment/policy seeds and checkpoint provenance for later analysis.

Use **sampled** to inspect the reported primary policy and **argmax** to diagnose
deterministic loops. A single-episode viewer has its own reproducible random
stream; it does not reproduce the exact batched test trajectory just by matching
the environment seed. Inspecting, changing tabs and clicking cells never advances
that stream. A manual override or policy-mode change is an intervention.

Viewer regression checks:
`python -m unittest discover -s experiments -p test_stage1_debug.py`.

`python -m unittest discover -s experiments -p test_kaggle.py` runs the focused
regression tests. The environment also passes SB3's Gymnasium `check_env`.

Old logs are retained under `logs/archive/2026-11-15_pre_fix/`, with separate
directories for legacy-config runs and pre-fix Kaggle runs. They are not evidence
for this new benchmark. The old 4x4 final SR was 84%/86%, not 100%.

Next stages, not implemented or claimed complete: 4x4 dynamic continuous dirt
with stochastic transitions, then 7x7. Establish continuing cleanliness metrics
for those stages before carrying over this episodic all-clean success definition.
