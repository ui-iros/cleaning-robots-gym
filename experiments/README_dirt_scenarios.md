# Two dirt-arrival experiments

The previous completed Section-3 run
`dyn7_section3_progress_stay0_10m_seed123_20261115_151113` is the **baseline**:
probability .05, no cooldown, progress reward, Stay 0. It is not the rare scenario.
Use `--scenario baseline` to rerun that task. Both `rare` (.005) and `cooldown`
(.05 with 20 updates of protection) are new experiments relative to that run.
Earlier remaining-reward or clear-cell-bonus runs are different configurations.

Paste latest kaggle.py into Kaggle after the pip cell. Run one scenario per
Save Version. Change '--scenario','rare' in the footer to 'cooldown' for the
second experiment. Both train fresh, 7x7, horizon 2000, 10M transitions, seed 123,
progress reward, Stay 0, no action masks or policy memory, no forced cleaning.

| Scenario | Event probability per cell/step | Post-clean cooldown |
|---|---:|---:|
| baseline | .05 | 0 |
| rare (default) | .005 | 0 |
| cooldown | .05 | 20 |

Base event size U(0,.10), multiplied by category weights. Rare changes P_dirt
within Section 3's structure. Cooldown is a separate task extension with hidden
environment timers, not part of the paper or the 14-feature policy observation.
It skips 20 growth updates including the cleaning transition (then the next 19).
Only clearing positive dirt starts a cooldown; cleaning an empty cell cannot
extend it. Initially clean cells have no cooldown. All timers reset per episode.

--spawn-probability and --cooldown-steps permit explicit overrides. --config
overrides scenario task settings; inspect resolved config in manifest.json.
Run names include scenario, probability, cooldown and seed. Snapshots preserve
the exact task for the experiment viewer. Neither scenario guarantees Stay use
or all-clean SR; compare cleanliness, depletion, Stay and time spent all-clean.
