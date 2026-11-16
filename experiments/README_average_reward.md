# Average–remaining versus discounted–progress

Latest notebook footer runs baseline + average, 7x7, horizon 2000, 10M steps.
Change '--objective','average' to 'discounted' for the other formulation.
Scenario baseline/rare/cooldown remains selectable independently. Compare on the
same scenario, horizon, training seeds, validation seeds and training budget.

Average branch is an experimental differential PPO implementation:
rho estimates raw reward per transition with update beta=.001 per vector step;
training reward is r-rho; gamma=1, lambda=.95. Thus the critic learns differential
values and TD errors r-rho+h(next)-h(current), not discounted raw returns.
PPO still uses its clipped policy update and advantage normalization. This is
an average-reward approximation, not a convergence guarantee or a validated
published average-PPO implementation. Simply changing gamma was not sufficient.

Reward centering happens before timeout bootstrap. Timeout value estimates are
excluded from rho. Monitor files, evaluation returns and rewards in the viewer
remain RAW environment rewards. Manifest identifies the optimizer, beta and
reward formula. Best checkpoint metadata and results contain the rho estimate.
Models use the usual PPO policy format and are loadable by the experiment viewer.
There is no resume-training feature; rho is recorded for audit, not automatically
restored by PPO.load without a training environment.

The environment still resets at the horizon; this affects sampled state occupancy
and rho. A finite rollout/reset experiment approximates the continuing objective,
not an exact infinite-duration stationary evaluation. Use longer-horizon checks
and multiple seeds before making paper performance claims.

Discounted branch: progress global reward, gamma=.995, no reward centering.
Average branch: remaining global reward, differential critic as above.
Other local costs/rewards stay the same. Raw returns across these formulas are
not directly comparable; compare physical dirt/depletion metrics.

This document supersedes older notes saying average is unavailable or merely a
remaining-reward alias. Old checkpoints still represent their recorded algorithm.
The smoke_differential_average_h32 run checks execution only, not performance.
