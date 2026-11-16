# Kaggle: 4x4 dynamic, stochastic, continuous dirt

> Next-run defaults updated after reviewing 4x4 runs on 15 November 2026:
> **7x7, horizon 2000, 5M timesteps**, seed 123, 100 test episodes.
> The 4x4 setup described below is the completed baseline; to reproduce it use
> `--grid 4 --horizon 500 --timesteps 2000000`. Existing snapshots are unchanged.


`kaggle.py` now runs this stage. The verified static script was renamed to
`kaggle_100_memory.py` without changing its environment or policy.
Its 4x4/7x7 200/200 results used **memory + action masks + sampled policy**.
They are not evidence for a memory-free model. `kaggle_paper.py` was removed.

## Run on Kaggle

```python
!pip install -q stable-baselines3 gymnasium matplotlib
!python kaggle.py --run-name dyn4_seed123
```

Only upload this one Python file. It has no project-local imports and does not
require sb3-contrib. It may also be pasted as one complete notebook cell, with
the pip command above it. The notebook runner ignores unrelated kernel flags
and archives the cell automatically for the viewer. Default footer: discounted
objective, grid 4, 2M timesteps, seed 123, 100 test episodes.
`--objective average` selects remaining-dirt reward; PPO still optimizes discounted
returns with gamma .995, rather than an average-reward learning algorithm.

Defaults: grid 4, horizon 500, 2M training transitions, seed 123, 8 environments,
CPU with one Torch thread. Validation every 50k on 32 fixed seeds, final evaluation
on 100 disjoint seeds for both sampled and argmax policies, best and last models.
There is no early stop based on all-clean SR in this continuing task.

Outputs: `logs/stage2_dynamic_stochastic_continuous/4x4/<run-name>/` with manifest,
source snapshot/hash, library versions, per-environment Monitor files, validation
CSV/plot, models, best-checkpoint metadata, per-episode test CSVs and results JSON.
Existing runs cannot be overwritten. Use `--skip-test` for tuning experiments.

## Paper structure, and explicit configuration choices

The reference is Sections 3-4 and Appendix A of the supplied manuscript
`mrl26_2306217430 (5).pdf`. Section 5's old experimental constants are not reused.

- Ordinary feed-forward PPO, no recurrent memory, visited/observed map, action
  masking, novelty bonus, completion bonus, or scripted return-to-dock rule.
- 14 inputs: normalized row/column, battery, nine local statuses, dock delta_x/y.
  Local statuses are 0 blocked, 1 dock, 2+d elsewhere. Actual continuous d is
  retained; category bins are used only for dirt accumulation weights.
- Dock offset uses sign(delta)*ceil(3*abs(delta)/(dimension-1)), normalized by 3.
  x increases east; y increases north; array rows increase south. Thus a dock
  north of the robot has positive delta_y. This is not clipped odometry.
- Valid movement succeeds with probability .9 (the paper calls this p_slip).
  Failure leaves the robot in place. Blocked movements also remain in place.
- Independent uniform energy consumption: move U(.8,1.2), clean U(1.6,2.4),
  Stay U(.05,.15); charging at dock U(4,6). Battery capacity 100; starts at 100
  (a degenerate initial distribution, allowed by the formulation).
- Cleaning removes min(current dirt, U(.8,1.2)); the same distribution is used
  for every dirt level. Dmax=3. Battery is continuous too.
- After cleaning, each cleanable cell gets U(0,.02) multiplied by category weight
  (1,.6,.3,0) for Clean/Low/Medium/High using the paper's 0/.4Dmax/.8Dmax cutoffs.
  The update is capped at Dmax; dock and obstacles are excluded.
- Initial dirt: category mixture (.45,.25,.20,.10), then uniform continuous dirt
  within that category's range (clean category is exactly zero).
- Depletion outside dock forces relocation with battery zero, without resampling
  dirt or terminating the rollout. The agent must subsequently charge.
- Continuing task: terminated always false; truncated at horizon 500.

These distribution parameters are new **explicit experiment choices**, not values
specified by Sections 3-4. They are starting settings, not a claim of successful
tuning for the new stochastic task.

Retained tuned costs: move .05, clean .1, charge .05, Stay 1, relocation 60;
invalid-clean/charge penalties 2. Alpha_clean=15 gives reward 5 per actual unit
removed because Dmax=3. Global reward uses the paper's normalized dirt delta with
alpha_global=10. `--reward-mode remaining` instead penalizes normalized remaining
dirt, still with discounted PPO; it is not an average-reward learning algorithm.

The only requested structural reward deviation is **negative Stay reward** (paper
action-specific Stay reward is zero). No extra collision/slip penalty is added:
movement cost is the same for all movement outcomes, per the paper formula.

PPO: MLP [128,128], lr=.0003, gamma=.995, lambda=.95, entropy=.03, rollout=256
per environment, batch=256, epochs=4, clip=.2, gradient limit=.5, target KL=.03.
All settings are stored in source/manifest; task constants can be overridden with
`--config task_config.json` (TaskConfig fields). That JSON takes precedence over
task flags. Training flags remain independent.

## Evaluation meaning

Best checkpoint minimizes time-averaged normalized total dirt, then depletions,
then maximizes return on fixed validation seeds. Test seeds never select models.
Also report final dirt, exact clean-cell fraction, near-clean-cell fraction,
all-clean time fraction and final all-clean rate. Near-clean means d <= .05Dmax;
it is explicitly a diagnostic tolerance and never changes physics or rewards.

With positive continuous regrowth on clean cells, exact all-clean after a step is
almost surely unattainable under these defaults. Do not interpret zero exact SR
as the old static task's failure criterion; use sustained cleanliness metrics.

This new experiment has only been smoke-tested locally, not trained to a claimed
SR. The experiment viewer supports both the static MaskablePPO and dynamic PPO
formats, loading the matching environment from the hash-verified source snapshot.
Download the whole run folder, then run `python experiments/viewer.py --model
"path/to/run/best_model.zip"`. Keep its manifest and source snapshot with the model.
