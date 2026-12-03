"""Zero-shot grid-size diagnostic for frozen Stage 2 7x7 last policies."""

import csv
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch

from trace_last_policy import load_actor, load_source


torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports" / "robustness_grid_size_7x7_policy"
OUT.mkdir(parents=True, exist_ok=True)


def install_sb3_stubs():
    """Source snapshots only need these names defined; no SB3 training code is run."""
    sb3 = types.ModuleType("stable_baselines3")
    sb3.__version__ = "evaluation-stub"
    sb3.PPO = type("PPO", (), {})
    callbacks = types.ModuleType("stable_baselines3.common.callbacks")
    callbacks.BaseCallback = type("BaseCallback", (), {"__init__": lambda self, *a, **k: None})
    monitor = types.ModuleType("stable_baselines3.common.monitor")
    monitor.Monitor = type("Monitor", (), {})
    vec_env = types.ModuleType("stable_baselines3.common.vec_env")
    vec_env.DummyVecEnv = type("DummyVecEnv", (), {})
    common = types.ModuleType("stable_baselines3.common")
    sys.modules.update(
        {
            "stable_baselines3": sb3,
            "stable_baselines3.common": common,
            "stable_baselines3.common.callbacks": callbacks,
            "stable_baselines3.common.monitor": monitor,
            "stable_baselines3.common.vec_env": vec_env,
        }
    )


install_sb3_stubs()


def resize_environment(env, grid_size):
    """Extend a constructed 7x7 environment to 10x10 without changing its five obstacles."""
    if grid_size != 10:
        return
    env.rows = env.cols = 10
    env.cells = [(r, c) for r in range(1, 11) for c in range(1, 11)]
    env.cleanable_cells = [
        p for p in env.cells if p != env.dock and p not in env.obstacles
    ]


rows = []
model_roots = sorted(
    (ROOT / "logs" / "kaggle" / "stage2_7x7_gae0995").rglob("manifest.json")
)
for manifest_path in model_roots:
    folder = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    training_seed = int(manifest["arguments"]["seed"])
    module = load_source(folder / "source_snapshot.py")
    predict = load_actor(folder / "last_model.zip")

    for grid_size in (4, 7, 10):
        for episode in range(20):
            config = dict(manifest["config"])
            config["grid_size"] = grid_size if grid_size in (4, 7) else 7
            config["max_steps"] = 500
            env = module.StandaloneCleaningRobotEnv(module.TaskConfig(**config))
            resize_environment(env, grid_size)
            obs, _ = env.reset(seed=86000 + episode)

            row = {
                "training_seed": training_seed,
                "grid_size": grid_size,
                "episode": episode,
                "initial_dirt": env.initial_dirt,
                "normalized_dirt": 0.0,
                "near_clean": 0.0,
                "depletions": 0,
                "blocked": 0,
                "away_charge": 0,
                "stay": 0,
                "clean_actions": 0,
                "dirt_removed": 0.0,
            }
            visited = set()
            for _ in range(500):
                action, _ = predict(obs)
                position = tuple(env.pos)
                visited.add(position)
                row["away_charge"] += int(action == 5 and position != env.dock)
                row["stay"] += int(action == 6)
                row["clean_actions"] += int(action == 4)
                obs, _, _, _, info = env.step(action)
                row["normalized_dirt"] += info["normalized_dirt"] / 500
                row["near_clean"] += info["near_clean_cell_fraction"] / 500
                row["depletions"] += int(info["battery_depleted"])
                row["blocked"] += int(info["blocked"])
                row["dirt_removed"] += float(info["dirt_removed"])

            row["final_dirt"] = sum(env.dirt.values())
            row["coverage"] = len(visited.intersection(env.cleanable_cells)) / len(
                env.cleanable_cells
            )
            rows.append(row)
        print(training_seed, f"{grid_size}x{grid_size}", "complete", flush=True)

with (OUT / "episodes.csv").open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

summary = {}
for grid_size in (4, 7, 10):
    selected = [row for row in rows if row["grid_size"] == grid_size]
    summary[f"{grid_size}x{grid_size}"] = {
        key: float(np.mean([row[key] for row in selected]))
        for key in (
            "initial_dirt",
            "normalized_dirt",
            "near_clean",
            "final_dirt",
            "coverage",
            "depletions",
            "blocked",
            "away_charge",
            "stay",
            "clean_actions",
            "dirt_removed",
        )
    }
    summary[f"{grid_size}x{grid_size}"].update(
        episodes=len(selected),
        depletion_free_fraction=float(
            np.mean([row["depletions"] == 0 for row in selected])
        ),
    )

(OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
