# cleaning-robots-gym/scripts

This folder contains example training loops for the environment in
`cleaning_robots_gym/envs`, together with evaluation, plotting, and video tools.
It is a top-level repository directory, separate from the installed package.

Run these commands from the repository root after installing `.[research]`.

| Script | Purpose |
| --- | --- |
| `train.py` | Train selected algorithms and seeds; skip existing results |
| `train_multiseed.py` | Run the multi-seed benchmark and summary workflow |
| `a2c.py`, `dqn.py`, `ppo.py`, `sac.py`, `trpo.py` | Algorithm configurations and training functions |
| `common/sb3_experiments.py` | Shared training, evaluation, and plotting helpers |
| `evaluate_policy.py` | Evaluate saved policies and collect research metrics |
| `compare_policy_quality.py` | Inspect saved A2C/SAC policy-quality metrics |
| `simulate.py` | Run saved policies and export trajectories |
| `aggregate_results.py` | Aggregate existing multi-seed results |
| `plot_learning_curves.py` | Generate multi-seed learning curves |
| `plot_comparison.py` | Generate algorithm comparison figures |
| `tabular_experiment.py` | Existing tabular-method experiment workflow |
| `record_video.py` | Record random or saved-policy rollouts; export MP4/GIF |
| `viewer.py` | Compatibility launcher for the packaged Tkinter viewer |
| `check_distribution.py` | Validate wheel/sdist contents before uploading |
| `check_installation.py` | Check the installed environment and optional video |

Use `--help` on scripts with command-line options. `_bootstrap.py` supports
direct script execution from an uninstalled checkout.

The interactive viewer only requires `.[video]` for random or manual actions;
saved policies require `.[research]`. Run `python scripts/viewer.py --help`.
The viewer itself lives in `cleaning_robots_gym/viewer.py` and can be launched
without the scripts directory using `python -m cleaning_robots_gym --viewer`.
