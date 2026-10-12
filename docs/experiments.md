# Journal Environment and Experiment Outputs

The public Gymnasium identifier is `CleaningRobots-v0`. Its canonical
parameters are defined in `cleaning_robots_gym/envs/common/defaults.py`.
This is the former configuration 2. Configuration 1 is no longer included.

Environment code belongs in `cleaning_robots_gym/envs/`. Training algorithms,
benchmark runners, and analysis belong in `scripts/`.

Default experiment paths resolve relative to the repository, regardless of the
current working directory. Saved models and raw results stay under `logs/`.
The comparison and learning-curve scripts export publication figures into
`docs/media/`.
Historical results previously tracked under `code/logs/` are retained under
`logs/`. Ignoring this directory prevents new outputs from being added; it does
not remove these historical files from Git.

Existing result directories and filenames retain their historical `v2` suffix,
such as `logs/multiseed_v2/ppo/seed_12345/ppo_v2_policy.zip`. The suffix identifies
the previous experiment naming scheme; the environment used by current runners
is `CleaningRobots-v0`. Renaming existing artifacts would break model lookup and
skip-existing checks unless readers and files were migrated together.

Installing the package does not install or run the research scripts. Use
`pip install -e ".[research]"` in this repository to reproduce experiments.
