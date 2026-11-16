# Current Kaggle experiment: Section 3 discounted branch

This supersedes earlier dynamic tuning/occasional-dirt README instructions.
Default kaggle.py: 7x7, horizon 2000, 10M transitions, seed 123, learning rate
1e-4, PPO gamma .995, 128 validation episodes and 100 final test episodes.

The reward is progress global reward plus the paper's local cleaning, movement,
charging and relocation terms. Stay action reward is zero. No clear-cell bonus,
memory, masks, success termination, or just-cleaned growth exemption is used.
Remaining reward/average objective and legacy tuning 2-5 are rejected to prevent
an accidental mismatch with the discounted branch. Old snapshots stay reproducible.

Occasional growth is an explicit choice of P_dirt allowed by Section 3:
95% zero; otherwise U(0,.10), then category weights (1,.6,.3,0).
The same law applies to all cleanable cells after cleaning. A freshly cleaned cell
can receive new dirt immediately. These numbers, horizon and PPO settings are
experiment choices, not constants specified in Section 3. Section 4 is not the
implementation target. Render heatmaps do not alter policy input or transitions.

Horizon 2000 allows observation of repeated cleaning/charging/waiting. It does
not guarantee learning Stay, nor change PPO's discount factor. Exact all-clean SR
is not the primary dynamic metric; evaluate dirt, depletion and action behavior.
Checkpoint selection still uses the declared depletion constraint as an evaluation
protocol, not an extra reward or forced navigation rule.

Paste the full latest script after the dependency-install cell in Kaggle and
Save Version / Run All. The footer contains all default experiment arguments.
