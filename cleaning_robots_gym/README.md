# cleaning_robots_gym

Main source package for the Gymnasium-compatible cleaning robot environment.

The default environment is registered as `CleaningRobots-v0` and loads the
journal v0 parameters from `envs/common/defaults.py`.

`envs/` contains scenarios, `utils/` contains shared helpers, and `wrappers/`
contains observation, reward, and action adapters. Example training loops live
in the repository's top-level `scripts/` directory.
