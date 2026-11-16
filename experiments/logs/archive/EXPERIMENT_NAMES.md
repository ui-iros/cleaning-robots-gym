# Experiment folder names

7x7 folders were renamed by configuration, without dates or seeds. Original
manifest arguments and source snapshots are preserved for reproducibility.
Seed remains available in manifest.json. Repeated future default runs use
_repeat2, _repeat3, etc. Explicit run names still refuse overwriting.

Static comparison:
- static_stayminus1_lr3e-4_h2000_2m: original 090240, sampled SR 97/100.
- static_stay0_lr3e-4_h2000_2m: original 234232, change Stay only, SR 100/100.
- static_stayminus1_lr1e-4_h2000_5m: reduced learning rate, SR 0/100.
- static_stay0_lr1e-4_h2000_5m: reduced learning rate and Stay zero, SR 0/100.

Dynamic names specify optimizer, reward, scenario, event probability p, cooldown
cd, Stay cost, alpha_global a, learning rate lr, horizon h, and training budget m
(millions of transitions). Average means the new differential implementation;
discounted_remaining identifies older runs that were NOT average-reward learning.
every_step identifies the earlier growth mechanism. clearbonus identifies the
old extra cleaning reward and same-step growth exclusion. h32 runs are smoke tests.

Baseline p=.05; rare p=.005; cooldown p=.05/cd=20. Only compare objectives within
the same scenario. Different scenarios change the task. All success/cleanliness
claims refer to sampled best_model unless explicitly labeled otherwise.

New static best has 100/100 success but argmax 0/100; last sampled is 12/100.
Keep best_model.zip for this result. Dynamic rare exposes a selection tradeoff:
depletion-constrained best can be an inactive early checkpoint. Report both dirt
and depletion and inspect learning before concluding that rare is successful.
