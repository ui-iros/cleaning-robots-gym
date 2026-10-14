# Cleaning Robots Gym

A reinforcement-learning environment built on The Farama Foundation's
[Gymnasium](https://github.com/Farama-Foundation/Gymnasium) for cleaning-robot
research.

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
other applications. On Windows PowerShell:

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

For the viewer and video tools only, `python -m pip install -e ".[video]"`
is sufficient. Use the same interpreter for installation and execution:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[video]"
.\.venv\Scripts\python.exe -m cleaning_robots_gym --render-mode human
```

Use `python -m cleaning_robots_gym` to launch the environment viewer.
Source checkouts may include changes not yet available in the PyPI release.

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
The package includes the interactive viewer; trained checkpoints are not bundled.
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

| Property | Value |
| --- | --- |
| Action Space | `Discrete(7)` |
| Observation Space | `Box(low, high, (14,), float32)` |
| Create | `gymnasium.make("CleaningRobots-v0")` |

For the default benchmark, `low = [0] * 12 + [-3, -3]` and
`high = [7, 7, 100] + [5] * 9 + [3, 3]`. These bounds describe the
observation container, not a claim that every component varies continuously.
Import `cleaning_robots_gym` before creating the environment to register its ID.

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

Rendering is optional. Leave `render_mode=None` (the default) for training
without visualization. Use `render_mode="human"` for an interactive viewer,
`render_mode="rgb_array"` for image/video export, or `render_mode="ansi"`
for text output. Graphical rendering requires the corresponding optional
dependencies; training without visualization does not require a display.

### Interactive Viewer

The packaged viewer is included starting with `0.1.0a2` (not yet published).
After that release is available, no clone is needed:

```bash
python -m pip install --upgrade --pre "cleaning-robots-gym[render]"
python -m cleaning_robots_gym
```

For this source checkout, run `python -m pip install -e ".[render]"` first.
The equivalent commands `cleaning-robots-viewer` and
`python -m cleaning_robots_gym --viewer` also launch the viewer.
`python scripts/viewer.py` remains a source-checkout compatibility entry point.

The viewer includes Play/Pause, single-step execution, seeded Reset, action
selection, playback speed, and PNG export. The red dashed boundary marks the
robot's local 3x3 cell-status observation, including its own cell. At grid edges,
only the in-grid portion is outlined; out-of-grid neighbors are encoded as
blocked. The full map remains visible for analysis, not as additional policy
input. All renderers use the same cell symbols and legend.

Row numbers appear on the left and column numbers above the map.
`Dirty cells` counts cells whose dirt level is greater than zero;
`Total dirt level` sums their dirt levels. The controller label distinguishes
random actions, a loaded policy, and manual control. Directions are displayed
as North, South, East, and West rather than single-letter abbreviations.

To inspect a saved policy, install `.[research]` and supply its checkpoint:

```bash
python -m cleaning_robots_gym --viewer --algorithm ppo --model_path path/to/ppo_policy.zip
```

Without a checkpoint, Policy mode samples random actions; it is not a trained
policy. The Tkinter controls display the shared Pygame RGB renderer, so PNGs
and `RecordVideo` exports retain the same visual definitions. Tkinter must be
available in the Python installation (`python -m tkinter` checks availability).

### Grid and Layout Configuration

The viewer provides Journal benchmark, Random layout, and Custom layout.
The interactive size range is 2x2 to 20x20. Set dimensions, obstacle count
(random mode), and seed, then use Apply & reset. In Custom layout, Edit layout
opens a cell editor with obstacle, dock, and erase tools. Layouts with unreachable
free cells, invalid coordinates, or obstacles on the dock are rejected.
Save config and Load config exchange JSON files containing the full environment
configuration and seed. Selecting a draft mode or editing cells does not mutate
the active simulation until applied. Applying a layout starts a new rollout.

Random layouts use seeded sampling with a connected-region fallback for dense
maps, not uniform sampling over all connected layouts. Reset with the same seed
reproduces the layout; change the seed and apply for another layout. Obstacles
remain fixed during each rollout. For library use:

```python
env = gym.make("CleaningRobots-v0", config={
    "grid_rows": 10,
    "grid_cols": 12,
    "obstacle": {"mode": "random", "count": 15},
})
obs, info = env.reset(seed=42)
env.close()
```

For a fixed custom map, use `mode="fixed"`, a matching `count`, and a
`positions` list of `[row, column]` pairs; `dock_position` is configurable too.
Explicit candidate maps remain supported via `mode="sampled"` and `layouts`.
Random maps are generated directly rather than enumerating every combination.

The default journal configuration is unchanged. Custom dimensions/layouts are
different task instances, not replacements for the paper's frozen benchmark.
A checkpoint trained on the benchmark is not guaranteed to generalize to them:
coordinate normalization, navigation distances, and battery requirements change.
Grid layout belongs to the simulator state; the local observation is not a full
map. Describe any randomized-layout distribution explicitly in research reports.

`CleaningRobots-v0` uses the 7x7 benchmark parameters defined in
`cleaning_robots_gym/envs/common/defaults.py`.
Like BlueSky-Gym, benchmark defaults live in environment source code. External
YAML configurations can still be passed explicitly using `config_path`.

The Gymnasium interface provides an entry point for reinforcement-learning
frameworks such as [Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/master/)
and [RLlib](https://docs.ray.io/en/latest/rllib/index.html).
The included training scripts use Stable-Baselines3; an RLlib training pipeline
is not included.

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

## Web Simulation

The companion web-simulation repository is available at
[Cleaning Robots Web](https://github.com/ui-iros/cleaning-robots-web).
The Python viewer and Gymnasium `RecordVideo` examples above run directly
from this environment package and do not require the web application.

## License and Releases

The code is licensed under the [MIT License](https://github.com/ui-iros/cleaning-robots-gym/blob/main/LICENSE).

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
