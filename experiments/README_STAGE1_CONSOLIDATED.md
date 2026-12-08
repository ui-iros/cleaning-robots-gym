# Stage 1 consolidated record: local-observation static cleaning

This is the canonical record for the Stage 1 development experiments. It
consolidates the 40×40 and 50×50 investigations in one place; individual run
folders remain the reproducibility evidence. The large-grid work is a stress
test and diagnosis, not the final paper benchmark.

For an advisor-ready narrative, see
[`reports/ADVISOR_PROGRESS_REPORT.md`](reports/ADVISOR_PROGRESS_REPORT.md).

## Decision

The 50×50 local-observation setting is development-limited rather than a
promising benchmark setting for the current PPO formulation. We should stop
spending tuning budget on it, report the result as a scalability/partial-
observability finding, and return to the original target: the 7×7 benchmark.

This does **not** mean that PPO or the environment is proven unable to clean a
50×50 map with a different state representation, planner, curriculum, or
hierarchical policy. It means that the present 14-feature, no-memory PPO
protocol has reached a reproducible plateau and further scalar hyperparameter
tuning has not addressed the limiting mechanism.

## Frozen 50×50 protocol

The best development configuration is:

| Item | Value |
|---|---|
| Grid / map | 50×50, fixed `map_seed=2026` |
| Dirt | Static, no regrowth; initial probabilities `[.45,.25,.20,.10]` |
| Observation | 14 local features; no map memory, recurrence, frame stack, or action mask |
| Horizon | 10,000 steps |
| PPO | `gamma=.995`, `gae_lambda=.995`, `clip=.05` |
| Rollout | `n_steps=1024`, 8 environments, 1 Torch thread |
| Entropy | fixed `ent_coef=.005` |
| Learning rate | `3e-6 → 3e-7` |
| Reward | `reward_mode=remaining`, `alpha_global=40`, reward scale `.01` |
| Budget | 2,000,000 requested transitions (2,007,040 collected) |
| Checkpoint | `last_model` for the development comparison |

The warm-start parent is the same across the robustness sweep (SHA-256 prefix
`a1518ee6…e407`), and the training source is identical across seeds.

## Main result

The best single 50×50 run is seed 2 with **15 dirt remaining** at the standard
10,000-step evaluation. Extending that same policy to 20,000 or 30,000 steps
only reduced the trace to 7 dirt and then stalled; it did not reach zero. The
tail was dominated by `Stay`, not by successful exploration or charging.

The five-seed robustness sweep using the frozen configuration completed
successfully, but did not establish robust convergence:

| Seed | Final dirt | Never visited | Last cleaning step | Charge actions | Depletions |
|---:|---:|---:|---:|---:|---:|
| 0 | 152 | 106 | 8,078 | 0 | 0 |
| 1 | 41 | 29 | 8,103 | 0 | 0 |
| 3 | 152 | 106 | 9,162 | 0 | 0 |
| 4 | 30 | 22 | 8,492 | 0 | 0 |
| 5 | 186 | 124 | 9,226 | 0 | 0 |

Mean final dirt is 112.2 (median 152, range 30–186). The best new seed is
seed 4 with 30 dirt, still worse than the seed-2 comparator at 15. None of the
five runs reached zero dirt or had a certified convergence status.

Evidence is in the downloaded Kaggle outputs under
`tmp/s1-50-a40-e005-r1024-seed{0,1,3,4,5}/` and the launch manifest in
`reports/stage1_robustness/batch.json`.

## Experiments already performed

The following experiments were run and inspected; they should not be repeated
as if they were new evidence.

### Scale and base-policy comparisons

- 40×40 no-memory comparison, using the corresponding local-observation setup.
- 50×50 no-memory baseline and warm-start from the same parent policy.
- Alpha/global-weight variants including 30, 40, and 50; alpha 40 was the
  strongest single development result.
- Entropy variants including `.03`, `.005`, and `.001`; lowering entropy did
  not solve coverage.
- The alpha-40, entropy-.005, rollout-1024 run (seed 2) is the current single
  best result, not a robust multi-seed solution.

### PPO optimization and credit-assignment tuning

- Rollout lengths 256, 1024, 2048, and 4096.
- One versus four PPO epochs.
- Lower actor learning-rate schedules and slower-update variants.
- Reward-scale variants (`.001`, `.005`, `.01`, `.05`).
- Value-function coefficient/scaling variants, including multiseed controls.
- Parent-KL and related conservative-update controls.
- Tail-action-credit and Monte-Carlo critic diagnostics.
- Checkpoint-route comparisons (`best`, `last`, and intermediate checkpoints).

The consistent pattern is that optimizer changes move the plateau but do not
create a reliable route to the unvisited tail of the map.

### Battery and charging interventions

- A 3×3 charge-reward/charge-probability/rollout factorial (nine runners).
- Charge curriculum experiments.
- A policy-level forced-charge implementation with corrected log-probability
  credit assignment.
- Low-battery and return-to-dock diagnostics.

These runs did not produce meaningful charging in standard evaluation. The
important observation is that the policy usually has **zero depletions**: the
failure occurs before the battery penalty can teach a useful return route.

### Behavioural and environment diagnostics

- Full trajectory inspection, including the last-cleaning step and action
  counts.
- Reward-signal, visit/depletion, branch, and targeted-state audits.
- Local-dirt-priority and zero-dirt counterfactual rollouts.
- Extended-horizon rollouts to distinguish slow cleaning from terminal
  stalling.

These diagnostics separate implementation failures from a learning limitation:
the environment and saved configurations are internally consistent, but the
policy does not maintain enough information to systematically cover a 50×50
space.

## Diagnosis

The dominant failure is **coverage**, not raw cleaning ability or battery
capacity.

1. A 14-feature local observation does not identify which distant cells have
   already been visited or which branches remain unexplored.
2. The remaining-dirt reward provides delayed, aliased credit for a long route
   to a cell that is currently invisible.
3. The policy learns a productive local cleaning pattern, then reaches a
   terminal-tail regime around steps 8–9k. Once local actions no longer yield a
   reliable advantage, the policy stalls instead of inventing a systematic
   sweep.
4. `Charge=0` and `depletions=0` in the robustness traces show that the
   battery penalty is not the missing teaching signal. The robot generally
   fails to return/charge before battery exhaustion becomes relevant.
5. Increasing the horizon exposes the same issue: the agent spends extra steps
   repeating `Stay` rather than discovering the unvisited tail.

Thus “just tune entropy/alpha/rollout longer” is not a principled fix for this
configuration. A real 50×50 solution would require additional information or
structure, such as persistent coverage memory, frontier/visit features,
hierarchical navigation, a curriculum, or a planner-assisted benchmark.

## Position for the benchmarking paper

The paper should keep **7×7 as the primary benchmark**, as originally planned.
The 50×50 study is useful as a clearly labelled scalability stress test:

- It demonstrates that local PPO performance does not automatically scale with
  grid size.
- It reveals the interaction between partial observability, delayed coverage
  credit, and terminal stalling.
- It prevents an unsupported claim that a good 7×7 result generalizes to large
  arenas.

For the final 7×7 comparison, lock the task semantics before comparing DQN,
TRPO, PPO, A2C, and SAC. Report the same task-level metrics for every method:
zero-dirt success, final remaining dirt, coverage/never-visited cells,
time-to-clean (censored at the horizon), and battery depletions. Predeclare
whether the primary checkpoint is `best_model` or `last_model`, use the same
seed protocol for all algorithms, and report failures rather than selecting a
successful seed.

The 50×50 result should therefore be written as: *the current local-observation
PPO protocol reaches a strong but non-zero cleaning plateau on a fixed 50×50
stress test; robust zero-dirt convergence is not established, so the formal
algorithm benchmark remains the 7×7 task.*

## Recommended next step

Freeze the 50×50 development branch and move the remaining experiment budget to
the locked 7×7 benchmark and its multi-algorithm, multi-seed evaluation. Do not
use the single 50×50 seed-2 result as evidence of convergence or as the primary
paper result.
