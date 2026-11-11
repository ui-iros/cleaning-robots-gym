# Experiment Log: Cleaning Robots PPO

This folder records the PPO experiments performed while aligning the Gym
environment with the paper reward formulation and testing transfer to larger
grids.

## Current best checkpoint

```text
logs/ppo/7x7_adaptive_core_dyn_seed12345_ent0p003_steps500000/
```

Command used:

```powershell
.\.venv\Scripts\python.exe scripts\experiments\run_ppo.py 500000 12345 0.003 adaptive_core_dyn 0.1 cpu 7
```

The run uses PPO on a fixed 7x7 grid with dynamic dirt, entropy coefficient
0.003, CPU execution, and dirt-rate scale 0.1.

## Reward and environment changes

- The reward follows the paper components: movement, local cleaning, global
  cleanliness, charging, return-to-dock shaping, and relocation penalty.
- The auxiliary movement/coverage terms were removed from the core profile:
  `leave_dirty_penalty`, `visible_dirt_reward`, `nearby_dirt_reward`,
  `center_exploration_reward`, and `unvisited_cell_reward`.
- `move_cost=0.25` is used in the dynamic core profile. This gives repeated
  movement and bump/loop behavior a small cost while preserving exploration.
- Bumps still consume one battery unit, consistent with movement consumption.
- Away-from-dock charging is penalized with `away_charge_penalty=10`.
- Position coordinates are normalized to `[0,1]` so the observation scale does
  not depend on grid dimensions.
- The current observation follows the original 14-feature paper-style layout:
  normalized position, battery, local 3x3 status values, and relative dock
  direction. Derived battery-margin and shortest-path-distance features are
  not included.

## Main results

| Experiment | Timesteps | Success rate | Mean clean ratio | Mean final dirt | Relocations |
|---|---:|---:|---:|---:|---:|
| 4x4 adaptive core nondynamic | 300,000 | 100% | 100.00% | 0.00 | 0.00 |
| 7x7 adaptive core nondynamic, earlier profile | 500,000 | 70% | 99.47% | 0.77 | 0.00 |
| 7x7 adaptive core nondynamic, 1M tuning | 1,000,000 | 60% | 99.56% | 0.63 | 4.00 |
| 7x7 adaptive core dynamic, best checkpoint | 500,000 | 100% | 99.77% | 0.33 | 0.03 |

The 7x7 dynamic result is the current training benchmark. Success means that
the evaluation episode reached a completely clean environment at least once;
the environment itself does not terminate immediately on that event.

## Zero-shot transfer observations

The same 7x7 policy was evaluated without retraining on larger grids. The
transfer results were substantially lower than the 7x7 result, especially on
14x14. This is expected from the current partially observed formulation: the
policy sees a local 3x3 view and has never experienced the longer coverage and
return paths of a 14x14 grid.

The experiments showed that normalized coordinates and adaptive reward help,
but reward tuning alone cannot guarantee zero-shot coverage of far-away cells.
The coarse global dirt summary improved 10x10 behavior only partially and was
removed from the current baseline to keep the observation aligned with the
local-state formulation. A future improvement should compare curriculum
training or a formally specified coverage memory rather than adding ad-hoc
reward bonuses.

## How to continue training

Use the same command above and change the seed for an independent run:

```powershell
.\.venv\Scripts\python.exe scripts\experiments\run_ppo.py 500000 12346 0.003 adaptive_core_dyn 0.1 cpu 7
```

Do not compare runs only by mean reward. Use `success_rate`,
`mean_clean_cell_ratio`, `mean_final_dirt`, and `mean_relocations` in
`results.json`.
