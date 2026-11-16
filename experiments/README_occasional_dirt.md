# Occasional dirt variant

The latest dynamic script changes the task at the user's request. Results from
earlier snapshots cannot be compared as if this were only PPO tuning.

- Grid heatmap in both viewers now interpolates the actual dirt/Dmax value from
  white through yellow and red to purple. Categorical dots are omitted on grids.
- Independent per-cell dirt event probability: .05 each step. Default base event
  increment: U(0,.10), multiplied by the existing category weights.
- A cell cleared by Clean skips growth on that same transition. Thereafter its
  expected wait until the next growth event is 20 steps. No physical seconds are
  assumed. Dock and obstacles remain excluded.
- Clear-cell reward bonus: .2 only when positive dirt is reduced to exactly zero,
  before regrowth. Cleaning an already empty cell never receives this bonus.
  This makes the local reward for clearing even tiny dirt positive (.1 + 5*d),
  but global costs, battery penalties and learned action probabilities still apply.
- These are declared deviations from the paper's previous dynamics/reward.
  They encourage cleaning small dirt; they do not enforce a Clean action rule.
- Existing checkpoints retain their archived environment in the experiment viewer.
  Retrain with the latest kaggle.py to obtain the new dynamics and reward.
- Historical tuning presets still explicitly set increment maximum .02. The
  default notebook footer uses .10; inspect the resolved manifest when using presets.

The default clean-cell growth rate is .05 * .05 = .0025 dirt units per step
before category weighting, versus .01 under the earlier every-step U(0,.02).
Thus this task is easier in dirt arrival rate; new results must be labeled separately.
