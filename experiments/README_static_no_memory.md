# Static deterministic discrete dirt, without memory

> Canonical consolidated Stage 1 development record: see
> [`README_STAGE1_CONSOLIDATED.md`](README_STAGE1_CONSOLIDATED.md). It records
> the 40×40/50×50 tuning history, diagnosis, and the decision to keep 7×7 as
> the primary paper benchmark.

> Next-run defaults updated after reviewing 4x4 runs on 15 November 2026:
> **7x7, horizon 2000, 5M timesteps**, seed 123, 100 test episodes.
> The 4x4 setup described below is the completed baseline; to reproduce it use
> `--grid 4 --horizon 500 --timesteps 2000000`. Existing snapshots are unchanged.


`kaggle_100_nondyn_deter_diskret.py` is the NEW local-only experiment.
The name expresses the 100% SR target, not an achieved result. Previous 200/200
results used memory and masks and live under `logs/memory/`; their runnable
script is `kaggle_100_memory.py`.

## Paste into Kaggle and Save Version

Add this above the full script in one notebook cell, or in an earlier cell:

```python
!pip install -q stable-baselines3 gymnasium matplotlib
```

Paste the entire script. Its bottom runner already uses `parse_known_args`,
recognizes experiment flags, and otherwise runs explicit notebook defaults:

```python
main(['--objective','discounted','--grid','4','--timesteps','2000000',
      '--seed','123','--eval-episodes','100'])
```

Do not append a second call to main. For 7x7 change `--grid','4'` to `--grid','7'`
in the existing footer. Horizon defaults to 500 for 4x4 and 2000 for 7x7.
Both use a 2M transition budget, 8 environments, CPU, seed 123. PPO collects whole
rollouts, so actual transitions can slightly exceed the requested budget.

The notebook cell is automatically archived as `source_snapshot.py`, with hash
and manifest. Keep the whole output run folder when downloading for the viewer.
Running an uploaded .py file also works. Output:
`logs/no_memory/stage1_static_discrete_deterministic/<grid>/<timestamp>/`.

## Observation and transition contract

- Exactly 14 normalized inputs: row, column, battery, nine local statuses
  (C,N,E,S,W,NW,NE,SE,SW), relative dock delta_x and delta_y.
- No map memory, visitation history, recurrent policy, frame stacking or action
  masking. Unseen dirt is used only internally for reward and evaluation.
- Dirt is 0,1,2,3; Clean removes one unit; no regrowth. Initial maps are sampled
  independently, while transitions given the state/action are deterministic.
- Move costs 1 battery, Clean 2, Stay 0.1; Charge adds 5 at dock. Initial battery
  is 100. Relative distance uses the paper's signed ceiling scaling, x east/y north.
- Same paper-structured move/clean/charge/relocation/global rewards as the dynamic
  script, with tuned constants. Stay cost is 1 as requested. No visit bonus,
  observation bonus, completion bonus, extra collision penalty or battery mask.
- All-clean ends an episode for this static benchmark; the horizon truncates it
  otherwise. Depletion relocates to dock with zero battery, without resetting dirt.

`--objective discounted` selects the paper's global dirt-reduction formula.
`--objective average` selects the negative remaining-dirt formula. Both use
standard PPO with gamma=.995: the second option does NOT implement an average-
reward optimization algorithm. `--reward-mode` or JSON config can explicitly
override the reward formula; the resolved config is recorded in the manifest.

## Evaluation and viewer

Fixed validation seeds select the best checkpoint by SR, remaining dirt,
depletions, then steps. Final tests use disjoint seeds and report sampled and
argmax policies separately for best and last checkpoints. Primary result:
validation-selected best checkpoint with sampled actions. No 100% claim is made
until a fresh no-memory run supplies evidence. Zero initial-dirt maps count as
success at reset and are recorded in per-episode CSVs.

```powershell
python experiments/viewer.py --model "path/to/downloaded/run/best_model.zip"
```

The viewer loads the matching source snapshot and 14-feature observation.
`view_stage1.py --grid 4/7` remains a shortcut to the explicitly labeled old
memory benchmark; use the general viewer for new local-only checkpoints.
