# Rerun after 7x7 diagnosis

Exact batched sampled replay of static best_model, seeds 1000000..1000099,
policy seed 4242, reproduced all three failures: 1000017, 1000055, 1000062.
Each left one unit at (row 7, column 1), never visited in 2000 steps.
This is a navigation coverage failure, not skipping Clean on the current cell.
Argmax replay of seed 1000062 spent 1085 steps in (1,1), (1,2), (1,3), leaving
11 dirt units. No claim is made that the navigation problem is already solved.

Static next run: 7x7, horizon 2000, 5M transitions, progress reward, no memory,
no masks, no success termination. Learning rate 1e-4; validation 128 episodes.
Checkpoint ties now use time to first all-clean instead of constant episode length.
Failed episodes count as horizon in this capped-time diagnostic.

Dynamic next run: existing remaining-reward setup, horizon 2000, 10M transitions,
learning rate 1e-4, validation 128 episodes. Selection prefers validation depletion
rate <=0.05 per 1000 steps, then minimum dirt. If none passes, select minimum
depletion rate before dirt. This is a declared experimental acceptance threshold,
not a paper constant. It can trade some cleanliness for battery reliability.
The dynamic optimizer remains discounted PPO with remaining-dirt reward.

Existing results are immutable. Both next runs train from scratch. Improvements
require new evidence; dynamic continuous regrowth has no exact-all-clean SR target.
