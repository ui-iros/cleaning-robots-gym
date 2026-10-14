# Changelog

## Unreleased

### 0.1.0a2 (planned)

- Add a runnable package demo and fix direct-file imports against an older global install.
- Use a clear obstacle cross consistently in the grid and legend.
- Add a Tkinter rollout viewer with playback controls and PNG export.
- Ship the viewer inside the wheel with a `cleaning-robots-viewer` command.
- Add journal/random/custom layout controls, a dock/obstacle editor, and JSON configuration export/import.
- Generate seeded connected layouts without enumerating combinations; validate grid dimensions and reachability.
- Mark the local 3x3 cell-status observation with a red dashed boundary.
- Improve dock, robot, dirt symbols, legend contrast, and rollout metrics.
- Add grid coordinates, full action names, explicit controller labels, and separate dirty-cell/count-level metrics.
- Match BlueSky-Gym's envs/common, utils, wrappers, and scripts/common layout.
- Define unchanged benchmark defaults in Python instead of a config directory.
- Add seeded RecordVideo rollouts and MP4-to-GIF previews.
- Remove obsolete manuscript artifacts selected by the maintainers.
- Constrain Gymnasium to the range supported by Stable-Baselines3 2.7.
- Require Gymnasium 1.2.x and MoviePy 2 for video/research extras.
- Document PyPI installation, isolated environments, and Kaggle version conflicts.
- Add preprint/software citations and GitHub citation metadata.

## 0.1.0a1

- Package the journal environment as `CleaningRobots-v0` with one configuration.
- Separate the environment package from research scripts and generated results.
- Add optional rendering, video, and research dependencies.
- Add MIT licensing and PyPI/TestPyPI Trusted Publishing workflows.

The environment and research specification remain under review before the
journal benchmark is frozen.
