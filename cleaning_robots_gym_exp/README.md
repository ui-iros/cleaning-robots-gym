# Paper-aligned baseline (4x4)

This is an intentionally small experiment folder. It is separate from the
original package so the first iterations can be changed manually.

## Run the deterministic smoke test

```powershell
python cleaning_robots_gym_exp/manual_experiment.py
```

The first baseline uses the paper's state tuple `(g, b, z, delta)`, seven
actions, a continuous battery and continuous dirt levels. It disables the
random parts of the transition (`p_move=1`, cleaning amount fixed, dirt
accumulation zero) so the reward can be inspected first.

## Suggested manual iterations

1. Change only one action in `manual_experiment.py` and inspect the printed
   transition and reward.
2. Change `p_move` to `0.8` and repeat the same action several times.
3. Set `dirt_increment_mean` above zero to enable exogenous dirt accumulation.
4. Only after those checks, connect this environment to PPO.

## Gymnasium smoke test

```powershell
python cleaning_robots_gym_exp/gym_adapter.py
```

The adapter exposes `Discrete(7)` actions and a 14-value vector observation,
so a later PPO experiment can use `MlpPolicy`. The MDP logic remains in
`paper_baseline.py`; the adapter only provides the Gymnasium interface.

## Run the first PPO baseline

```powershell
python cleaning_robots_gym_exp/ppo_baseline.py
```

This trains PPO for 10,000 timesteps on the deterministic 4x4 task and writes
the policy and evaluation summary under `cleaning_robots_gym_exp/logs/`.
The baseline ends an episode when all dirt is removed; this success condition
is configurable as `terminate_on_clean` in the experiment config.

Inspect the learned action sequence with:

```powershell
& ".venv\Scripts\python.exe" cleaning_robots_gym_exp/inspect_ppo.py
```

This is a learning baseline, not yet a replacement for the original package.
