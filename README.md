# Cleaning Robots Gym

Gymnasium-compatible reinforcement-learning environment for the cleaning-robot
MDP described in the paper preprint.

Developed by the IROS Lab team, Faculty of Computer Science (Fasilkom),
Universitas Indonesia. The project is currently in alpha development.

![CleaningRobots-v0 random-policy rollout](https://raw.githubusercontent.com/ui-iros/cleaning-robots-gym/main/docs/media/cleaning-robots-v0.gif)

A seeded random-policy rollout recorded with Gymnasium `RecordVideo`.

## Installation

Install the latest alpha release from PyPI:

```bash
python -m pip install --pre cleaning-robots-gym
```

The PyPI package is named `cleaning-robots-gym`; import it as `cleaning_robots_gym`.
Use `--pre` while releases are alpha/beta. To reproduce the first alpha release,
use `python -m pip install cleaning-robots-gym==0.1.0a1`.

Optional dependencies for rendering, video, and research:

```bash
python -m pip install --pre "cleaning-robots-gym[render]"
python -m pip install --pre "cleaning-robots-gym[video]"
python -m pip install --pre "cleaning-robots-gym[research]"
```

### Isolated Environment

Use a virtual environment to keep this project's dependencies separate from
other tools such as Kaggle Environments. On Windows PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --pre cleaning-robots-gym
.\.venv\Scripts\python.exe -m pip check
```

On Linux/macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --pre cleaning-robots-gym
.venv/bin/python -m pip check
```

### Development Installation

To use the latest source and run the repository's experiment scripts:

```bash
git clone https://github.com/ui-iros/cleaning-robots-gym.git
cd cleaning-robots-gym
python -m pip install -e ".[research]"
```

The next release, `0.1.0a2`, limits Gymnasium to `>=0.29.1,<1.3.0`, matching the
supported range of Stable-Baselines3 2.7. Video and research extras require
Gymnasium 1.2.x and MoviePy 2.1.1 or newer. Until that release is uploaded, PyPI
continues to provide `0.1.0a1`; install from source to use these dependency fixes.

### Existing Kaggle Installation

`kaggle-environments==1.25.9` requires `gymnasium==1.2.0`. When intentionally
sharing its Python environment, request both constraints together:

```bash
python -m pip install --pre cleaning-robots-gym "gymnasium==1.2.0"
```

This addresses the Gymnasium version conflict. Missing dependencies reported for
`kaggle-environments` belong to that installation and are not dependencies of
Cleaning Robots Gym. A separate virtual environment avoids inheriting those
missing-dependency warnings.

## Repository Structure

```text
cleaning-robots-gym/
|-- cleaning_robots_gym/       # Installable environment package
|   |-- __init__.py           # Gymnasium registration and public imports
|   |-- envs/
|   |   |-- cleaning_robot_env.py
|   |   `-- common/defaults.py
|   |-- utils/                # Configuration loading helpers
|   `-- wrappers/             # Observation, reward, action adapters
|-- scripts/                  # Training, evaluation, plotting, video
|   `-- common/               # Shared training helpers
|-- docs/                     # Experiment documentation and figures
|   `-- media/
|-- logs/                     # Historical results; new outputs are ignored
|-- CITATION.cff              # Software and preprint citation metadata
|-- README.md
|-- pyproject.toml
`-- requirements.txt          # Full research dependencies
```

The layout follows the package/scripts/docs separation used by BlueSky-Gym.
Only the environment package is installed into the wheel. Research scripts and
generated experiment outputs are maintained separately.
Historical results already tracked in Git are retained under `logs/`; new,
untracked experiment outputs are ignored.

## Experiments

```bash
python scripts/train.py --algorithms ppo a2c --seeds 12345
python scripts/simulate.py --algorithm ppo --num_episodes 3
python scripts/aggregate_results.py --help
python scripts/plot_comparison.py
```

See [scripts/README.md](scripts/README.md) and [docs/experiments.md](docs/experiments.md).

## Usage

The package follows the same usage pattern as third-party Gymnasium libraries:

```python
import gymnasium as gym
import cleaning_robots_gym

cleaning_robots_gym.register_envs()
env = gym.make("CleaningRobots-v0")

obs, info = env.reset(seed=12345)
terminated = truncated = False
while not (terminated or truncated):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
env.close()
```

`CleaningRobots-v0` uses parameters in `cleaning_robots_gym/envs/common/defaults.py`,
the single 7x7 journal configuration previously kept as `config_2.yaml`.
Like BlueSky-Gym, benchmark defaults live in environment source code. External
YAML configurations can still be passed explicitly using `config_path`.

With the `[research]` extra, train directly using Stable-Baselines3:

```python
import gymnasium as gym
import cleaning_robots_gym
from stable_baselines3 import PPO

env = gym.make("CleaningRobots-v0")
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=10_000)
model.save("cleaning_robots_ppo")
env.close()
```

## RecordVideo

Install the `[video]` extra, then wrap an environment with
`render_mode="rgb_array"`:

```python
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import cleaning_robots_gym

cleaning_robots_gym.register_envs()

env = gym.make("CleaningRobots-v0", render_mode="rgb_array")
env = RecordVideo(
    env,
    video_folder="logs/videos",
    episode_trigger=lambda episode_id: True,
    name_prefix="cleaning-robots-v0",
)

obs, info = env.reset(seed=12345)
terminated = truncated = False
while not (terminated or truncated):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

env.close()
```

For a ready-to-run example, use:

```bash
python scripts/record_video.py --episodes 1 --steps_per_episode 500
```

To export MP4 episodes plus a GIF preview:

```bash
python scripts/record_video.py --episodes 2 --steps_per_episode 120 --gif docs/media/cleaning-robots-v0.gif
```

To record a trained policy with the same observation normalization used during
training, install `[research]` and provide a saved model:

```bash
python scripts/record_video.py --algorithm ppo --model_path logs/multiseed_v2/ppo/seed_12345/ppo_v2_policy.zip --output_dir logs/videos/ppo --gif docs/media/ppo-v0.gif
```

## License and Releases

The code is licensed under the [MIT License](https://github.com/ui-iros/cleaning-robots-gym/blob/main/LICENSE).
Copyright is attributed to Cleaning Robots Gym contributors; the lab affiliation
above does not establish institutional ownership of every contribution.

See [the release guide](https://github.com/ui-iros/cleaning-robots-gym/blob/main/docs/releasing.md)
for TestPyPI, Trusted Publishing, version updates, and the journal release checklist.

## Citing

If you use this environment in your research, please cite the accompanying
preprint. Its publication metadata will be updated when the journal article is
available:

```bibtex
@unpublished{harefa_cleaning_robots_mdp,
  author = {Harefa, Simforianus Jonathan Flonas and
            Muljawan, Farrel Athalla and Tarigan, Calvin Joy and
            Dewanto, Vektor and Jatmiko, Wisnu},
  title = {Benchmarking Deep Reinforcement Learning for Cleaning Robots
           Using Highly Customized MDPs},
  note = {Preprint}
}
```

For software-specific attribution, cite the version used in your experiments:

```bibtex
@software{cleaning_robots_gym,
  author = {Harefa, Simforianus Jonathan Flonas and
            Muljawan, Farrel Athalla and Tarigan, Calvin Joy and
            Dewanto, Vektor and Jatmiko, Wisnu},
  title = {Cleaning Robots Gym},
  year = {2026},
  version = {0.1.0a1},
  url = {https://github.com/ui-iros/cleaning-robots-gym}
}
```

Replace the software version with the release you actually used. Citation
metadata is also provided in [CITATION.cff](https://github.com/ui-iros/cleaning-robots-gym/blob/main/CITATION.cff).

## Acknowledgements

The package layout and usage documentation follow the third-party Gymnasium
library pattern illustrated by [BlueSky-Gym](https://github.com/TUDelft-CNS-ATM/bluesky-gym).
