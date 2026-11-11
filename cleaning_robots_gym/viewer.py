"""Interactive Tkinter viewer using the environment's RGB renderer."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from numbers import Integral
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import gymnasium as gym
import numpy as np
from PIL import Image, ImageTk

import cleaning_robots_gym
from cleaning_robots_gym.envs.common.defaults import JOURNAL_CONFIG
from cleaning_robots_gym.utils.layouts import validate_layout


class KaggleObservationAdapter(gym.ObservationWrapper):
    """Match the 14-value observation representation used by experiments/kaggle.py."""
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(14,), dtype=np.float32)

    def observation(self, observation):
        value = np.asarray(observation, dtype=np.float32).copy()
        # CleaningRobotEnv already stores row/column as [0, 1].  Do not
        # divide by grid size again; that would shift every position toward
        # -1 and make a Kaggle policy appear to behave incorrectly.
        value[0] = 2.0 * value[0] - 1.0
        value[1] = 2.0 * value[1] - 1.0
        value[2] = 2.0 * value[2] / self.unwrapped.battery_capacity - 1.0
        value[3:12] = np.clip(value[3:12], -1.0, 1.0)
        value[12:14] = np.clip(value[12:14], -1.0, 1.0)
        return np.clip(value, -1.0, 1.0).astype(np.float32)


class LayoutEditor:
    def __init__(self, parent, rows, cols, dock, obstacles, on_apply):
        self.rows, self.cols = rows, cols
        self.dock = dock if 1 <= dock[0] <= rows and 1 <= dock[1] <= cols else (1, 1)
        self.obstacles = {tuple(cell) for cell in obstacles if 1 <= cell[0] <= rows and 1 <= cell[1] <= cols}
        self.obstacles.discard(self.dock)
        self.on_apply = on_apply
        self.window = tk.Toplevel(parent)
        self.window.title("Custom layout")
        self.window.transient(parent)
        self.window.grab_set()
        self.tool = tk.StringVar(value="Obstacle")
        bar = ttk.Frame(self.window, padding=12)
        bar.pack(fill="x")
        for tool in ("Obstacle", "Dock", "Erase"):
            ttk.Radiobutton(bar, text=tool, value=tool, variable=self.tool).pack(side="left", padx=8)
        ttk.Button(bar, text="Clear", command=self.clear).pack(side="right")
        self.cell_size = max(12, min(48, (parent.winfo_screenheight() - 240) // rows,
                                     (parent.winfo_screenwidth() - 100) // cols))
        self.canvas = tk.Canvas(self.window, width=cols * self.cell_size + 36,
                                height=rows * self.cell_size + 36, background="#f6f7f9", highlightthickness=0)
        self.canvas.pack(padx=12)
        self.canvas.bind("<Button-1>", self.click)
        bottom = ttk.Frame(self.window, padding=12)
        bottom.pack(fill="x")
        self.summary = tk.StringVar()
        ttk.Label(bottom, textvariable=self.summary).pack(side="left")
        ttk.Button(bottom, text="Cancel", command=self.window.destroy).pack(side="right", padx=4)
        ttk.Button(bottom, text="Apply & reset", command=self.apply).pack(side="right", padx=4)
        self.draw()

    def clear(self):
        self.obstacles.clear()
        self.draw()

    def click(self, event):
        row, col = (event.y - 28) // self.cell_size + 1, (event.x - 28) // self.cell_size + 1
        if not (1 <= row <= self.rows and 1 <= col <= self.cols):
            return
        pos = (row, col)
        if self.tool.get() == "Dock":
            self.dock = pos
            self.obstacles.discard(pos)
        elif self.tool.get() == "Erase":
            self.obstacles.discard(pos)
        elif pos != self.dock:
            if pos in self.obstacles:
                self.obstacles.remove(pos)
            else:
                self.obstacles.add(pos)
        self.draw()

    def draw(self):
        self.canvas.delete("all")
        size = self.cell_size
        for row in range(1, self.rows + 1):
            self.canvas.create_text(14, 28 + (row - 0.5) * size, text=str(row), fill="#434f61")
        for col in range(1, self.cols + 1):
            self.canvas.create_text(28 + (col - 0.5) * size, 14, text=str(col), fill="#434f61")
        for row in range(1, self.rows + 1):
            for col in range(1, self.cols + 1):
                pos = (row, col)
                x, y = 28 + (col - 1) * size, 28 + (row - 1) * size
                fill = "#d3efdc" if pos == self.dock else "#434950" if pos in self.obstacles else "white"
                self.canvas.create_rectangle(x + 1, y + 1, x + size - 1, y + size - 1, fill=fill, outline="#c6d0de")
                if pos == self.dock:
                    self.canvas.create_text(x + size / 2, y + size / 2, text="D", fill="#22714a", font=("Segoe UI", 10, "bold"))
                elif pos in self.obstacles:
                    self.canvas.create_line(x + 4, y + 4, x + size - 4, y + size - 4, fill="white")
                    self.canvas.create_line(x + size - 4, y + 4, x + 4, y + size - 4, fill="white")
        self.summary.set(f"{self.rows} x {self.cols} | {len(self.obstacles)} obstacles")

    def apply(self):
        try:
            obstacles = validate_layout(self.rows, self.cols, self.dock, sorted(self.obstacles))
            self.on_apply(self.dock, obstacles)
        except (ValueError, tk.TclError) as exc:
            messagebox.showerror("Invalid layout", str(exc), parent=self.window)
            return
        self.window.destroy()


class PolicyViewer:
    def __init__(self, root, seed=12345, algorithm=None, model_path=None, initial_config=None, standalone_model=False):
        self.root = root
        self.seed = seed
        self.algorithm = algorithm
        # Preserve the checkpoint's experiment configuration when the user
        # changes only the seed or reapplies the journal layout.
        self.policy_config = deepcopy(initial_config) if initial_config is not None else None
        self.standalone_model = standalone_model
        self.env = gym.make(
            "CleaningRobots-v0",
            render_mode="rgb_array",
            config=deepcopy(initial_config) if initial_config is not None else None,
        )
        self.model = None
        self.policy_label = f"{algorithm.upper()} policy" if model_path is not None else "Random policy"
        self.sac_adapter = None
        try:
            if model_path is not None:
                from stable_baselines3 import A2C, DQN, PPO, SAC
                from cleaning_robots_gym.wrappers import ContinuousToDiscreteAction, NormalizedBoxObservation

                models = {"a2c": A2C, "dqn": DQN, "ppo": PPO, "sac": SAC}
                if algorithm == "trpo":
                    from sb3_contrib import TRPO

                    models["trpo"] = TRPO
                self.env = KaggleObservationAdapter(self.env) if standalone_model else NormalizedBoxObservation(self.env)
                if algorithm == "sac":
                    self.sac_adapter = ContinuousToDiscreteAction(self.env)
                self.model = models[algorithm].load(str(model_path), device="cpu")
        except Exception:
            self.env.close()
            raise

        self.running = False
        self.finished = False
        self.timer = None
        self.frame = None
        self.photo = None
        self.action = tk.StringVar(value="Policy")
        self.source = tk.StringVar(value=self.policy_label)
        self.speed = tk.DoubleVar(value=2.0)
        self.speed_label = tk.StringVar(value="2 steps/s")
        self.layout_mode = tk.StringVar(value="Journal benchmark")
        self.rows = tk.IntVar(value=7)
        self.cols = tk.IntVar(value=7)
        self.obstacle_count = tk.IntVar(value=5)
        self.seed_value = tk.IntVar(value=seed)
        self.custom_dock = (1, 1)
        self.custom_obstacles = deepcopy(JOURNAL_CONFIG["obstacle"]["positions"])
        self.applied_mode = "Journal benchmark"
        self.config_override = None
        root.title("CleaningRobots-v0 | Policy viewer")
        width = min(1040, root.winfo_screenwidth() - 60)
        height = min(860, root.winfo_screenheight() - 100)
        root.geometry(f"{width}x{height}")
        root.minsize(min(760, width), min(620, height))
        root.configure(background="#f6f7f9")
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TFrame", background="#f6f7f9")
        style.configure("TLabel", background="#f6f7f9", font=("Segoe UI", 10))
        style.configure("TButton", padding=(10, 7), font=("Segoe UI", 10))

        setup = ttk.Frame(root, padding=(18, 8))
        setup.pack(fill="x")
        ttk.Label(setup, text="Layout").pack(side="left", padx=(0, 8))
        self.mode_selector = ttk.Combobox(setup, textvariable=self.layout_mode, state="readonly", width=20,
                                         values=["Journal benchmark", "Random layout", "Custom layout"])
        self.mode_selector.pack(side="left", padx=(0, 8))
        self.mode_selector.bind("<<ComboboxSelected>>", self.update_layout_controls)
        self.edit_button = ttk.Button(setup, text="Edit layout", command=self.edit_layout)
        self.edit_button.pack(side="left", padx=4)
        ttk.Button(setup, text="Apply & reset", command=self.apply_layout).pack(side="left", padx=4)
        ttk.Button(setup, text="Save config", command=self.save_config).pack(side="right", padx=4)
        ttk.Button(setup, text="Load config", command=self.load_config).pack(side="right", padx=4)
        settings = ttk.Frame(root, padding=(18, 0))
        settings.pack(fill="x")
        self.size_inputs = []
        for label, variable, upper in (("Rows", self.rows, 20), ("Columns", self.cols, 20),
                                        ("Obstacles", self.obstacle_count, 399), ("Seed", self.seed_value, 2**32 - 1)):
            ttk.Label(settings, text=label).pack(side="left", padx=(0, 6))
            control = ttk.Spinbox(settings, from_=0 if label in ("Seed", "Obstacles") else 2,
                                  to=upper, textvariable=variable, width=10 if label == "Seed" else 5)
            control.pack(side="left", padx=(0, 14))
            self.size_inputs.append(control)
        self.update_layout_controls()

        bar = ttk.Frame(root, padding=(18, 12))
        bar.pack(fill="x")
        ttk.Label(bar, textvariable=self.source, width=14).pack(side="left", padx=(0, 12))
        # The legacy environment retains Stay for backward-compatible old
        # checkpoints, but it is not part of the current six-action policy.
        self.action_choices = {
            label: name for name, label in self.env.unwrapped.ACTION_LABELS.items()
            if name != "Stay"
        }
        self.selector = ttk.Combobox(bar, textvariable=self.action, state="readonly", width=10,
                                     values=["Policy", *self.action_choices])
        self.selector.pack(side="left", padx=(0, 12))
        self.selector.bind("<<ComboboxSelected>>", lambda _: self.refresh())
        ttk.Button(bar, text="Reset", command=self.reset).pack(side="left", padx=4)
        self.play_button = ttk.Button(bar, text="Play", command=self.toggle)
        self.play_button.pack(side="left", padx=4)
        self.step_button = ttk.Button(bar, text="Step", command=self.step_once)
        self.step_button.pack(side="left", padx=4)
        ttk.Button(bar, text="Save PNG", command=self.save).pack(side="right")

        speed_bar = ttk.Frame(root, padding=(18, 0, 18, 8))
        speed_bar.pack(fill="x")
        ttk.Label(speed_bar, text="Speed").pack(side="left", padx=(0, 12))
        ttk.Scale(speed_bar, from_=0.5, to=8, variable=self.speed, command=self.update_speed).pack(side="left", fill="x", expand=True)
        ttk.Label(speed_bar, textvariable=self.speed_label, width=12).pack(side="left", padx=(12, 0))
        self.canvas = tk.Canvas(root, background="#f6f7f9", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.paint)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.reset()

    def update_speed(self, _=None):
        self.speed_label.set(f"{self.speed.get():.1f} steps/s")

    def update_layout_controls(self, _=None):
        mode = self.layout_mode.get()
        for control in self.size_inputs[:2]:
            control.configure(state="disabled" if mode == "Journal benchmark" else "normal")
        self.size_inputs[2].configure(state="normal" if mode == "Random layout" else "disabled")
        self.edit_button.state(["!disabled"] if mode == "Custom layout" else ["disabled"])

    def dimensions(self):
        rows, cols = self.rows.get(), self.cols.get()
        if not (2 <= rows <= 20 and 2 <= cols <= 20):
            raise ValueError("The interactive viewer supports grids from 2x2 to 20x20.")
        return rows, cols

    def edit_layout(self):
        self.pause()
        try:
            rows, cols = self.dimensions()
            LayoutEditor(self.root, rows, cols, self.custom_dock, self.custom_obstacles,
                         lambda dock, obstacles: self.apply_custom(rows, cols, dock, obstacles))
        except (ValueError, tk.TclError) as exc:
            messagebox.showerror("Invalid grid", str(exc), parent=self.root)

    def apply_custom(self, rows, cols, dock, obstacles):
        config = {"grid_rows": rows, "grid_cols": cols, "dock_position": list(dock),
                  "obstacle": {"mode": "fixed", "count": len(obstacles), "positions": [list(cell) for cell in obstacles]}}
        self.replace_environment(config, "Custom layout", self.seed_value.get())
        self.custom_dock, self.custom_obstacles = dock, list(obstacles)
        self.obstacle_count.set(len(obstacles))

    def apply_layout(self):
        self.pause()
        try:
            mode = self.layout_mode.get()
            seed = self.seed_value.get()
            if mode == "Journal benchmark":
                self.replace_environment(deepcopy(self.policy_config), mode, seed)
                self.rows.set(7)
                self.cols.set(7)
                self.obstacle_count.set(5)
            else:
                rows, cols = self.dimensions()
                if mode == "Custom layout":
                    self.apply_custom(rows, cols, self.custom_dock, self.custom_obstacles)
                else:
                    config = {"grid_rows": rows, "grid_cols": cols, "dock_position": [1, 1],
                              "obstacle": {"mode": "random", "count": self.obstacle_count.get()}}
                    self.replace_environment(config, mode, seed)
        except (ValueError, tk.TclError) as exc:
            messagebox.showerror("Invalid configuration", str(exc), parent=self.root)

    def replace_environment(self, config, mode, seed):
        if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
            raise ValueError("Seed must be a nonnegative integer.")
        # Preserve the loaded experiment dynamics when only the layout changes.
        # Otherwise gym.make() would fill omitted fields from the default
        # benchmark, which could silently re-enable stochastic dirt.
        current_config = deepcopy(self.env.unwrapped.config)
        effective_config = current_config if config is None else deepcopy(current_config)
        if config is not None:
            effective_config.update(deepcopy(config))
        candidate = gym.make("CleaningRobots-v0", render_mode="rgb_array", config=effective_config)
        try:
            if self.model is not None:
                from cleaning_robots_gym.wrappers import NormalizedBoxObservation

                candidate = KaggleObservationAdapter(candidate) if self.standalone_model else NormalizedBoxObservation(candidate)
            obs, _ = candidate.reset(seed=seed)
            candidate.action_space.seed(seed)
        except Exception:
            candidate.close()
            raise
        self.pause()
        self.env.close()
        self.env, self.obs, self.seed = candidate, obs, seed
        self.sac_adapter = None
        if self.algorithm == "sac" and self.model is not None:
            from cleaning_robots_gym.wrappers import ContinuousToDiscreteAction

            self.sac_adapter = ContinuousToDiscreteAction(self.env)
        self.config_override = deepcopy(effective_config)
        self.applied_mode = mode
        self.env.unwrapped.render_layout = mode
        self.finished = False
        self.play_button.state(["!disabled"])
        self.step_button.state(["!disabled"])
        self.refresh()

    def save_config(self):
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension=".json", filetypes=[("JSON", "*.json")])
        if path:
            data = {"environment": "CleaningRobots-v0", "mode": self.applied_mode,
                    "seed": self.seed, "config": self.env.unwrapped.config}
            try:
                Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            except OSError as exc:
                messagebox.showerror("Save failed", str(exc), parent=self.root)

    def load_config(self):
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("JSON", "*.json")])
        if not path:
            return
        self.pause()
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("environment") != "CleaningRobots-v0":
                raise ValueError("Expected a CleaningRobots-v0 configuration export.")
            config = data["config"]
            if not isinstance(config, dict):
                raise ValueError("Config must be a JSON object.")
            rows, cols = config.get("grid_rows"), config.get("grid_cols")
            if not (isinstance(rows, int) and isinstance(cols, int) and 2 <= rows <= 20 and 2 <= cols <= 20):
                raise ValueError("The viewer supports grids from 2x2 to 20x20.")
            mode = "Journal benchmark" if config == JOURNAL_CONFIG else "Random layout" if config.get("obstacle", {}).get("mode") == "random" else "Custom layout"
            self.replace_environment(config, mode, data["seed"])
            self.layout_mode.set(mode)
            self.rows.set(rows)
            self.cols.set(cols)
            self.seed_value.set(self.seed)
            self.custom_dock = self.env.unwrapped.dock_pos
            self.custom_obstacles = list(self.env.unwrapped.obstacles)
            self.obstacle_count.set(len(self.custom_obstacles))
            self.update_layout_controls()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            messagebox.showerror("Invalid configuration", str(exc), parent=self.root)

    def pause(self):
        self.running = False
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        self.play_button.configure(text="Play")

    def reset(self):
        self.pause()
        self.obs, _ = self.env.reset(seed=self.seed)
        self.env.action_space.seed(self.seed)
        self.finished = False
        self.play_button.state(["!disabled"])
        self.step_button.state(["!disabled"])
        self.refresh()

    def toggle(self):
        if self.running:
            self.pause()
        elif not self.finished:
            self.running = True
            self.play_button.configure(text="Pause")
            self.tick()

    def tick(self):
        self.timer = None
        if self.running:
            self.advance()
            if self.running:
                self.timer = self.root.after(max(1, int(1000 / self.speed.get())), self.tick)

    def step_once(self):
        self.pause()
        self.advance()

    def advance(self):
        if self.finished:
            return
        try:
            choice = self.action.get()
            if choice != "Policy":
                action = self.env.unwrapped.ACTIONS.index(self.action_choices[choice])
            elif self.model is None:
                action = self.env.action_space.sample()
            else:
                action, _ = self.model.predict(self.obs, deterministic=True)
                action = self.sac_adapter.action(action) if self.sac_adapter else int(np.asarray(action).item())
                if self.standalone_model:
                    # Kaggle model: N,S,E,W,Clean,Charge -> legacy env indices
                    # N,S,E,W,Stay,Clean,Charge.
                    action = (0, 1, 2, 3, 5, 6)[action]
            self.obs, _, terminated, truncated, _ = self.env.step(action)
            self.finished = terminated or truncated
            if self.finished:
                self.pause()
                self.play_button.state(["disabled"])
                self.step_button.state(["disabled"])
            self.refresh()
        except Exception as exc:
            self.pause()
            messagebox.showerror("Simulation error", str(exc), parent=self.root)

    def refresh(self):
        source = self.policy_label if self.action.get() == "Policy" else "Manual control"
        self.source.set(source)
        self.env.unwrapped.render_source = source
        self.frame = Image.fromarray(self.env.render())
        self.paint()

    def paint(self, _=None):
        if self.frame is None:
            return
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if min(width, height) < 2:
            return
        scale = min(width / self.frame.width, height / self.frame.height)
        size = (max(1, int(self.frame.width * scale)), max(1, int(self.frame.height * scale)))
        self.photo = ImageTk.PhotoImage(self.frame.resize(size, Image.Resampling.LANCZOS), master=self.root)
        self.canvas.delete("frame")
        self.canvas.create_image(width // 2, height // 2, image=self.photo, tags="frame")

    def save(self):
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension=".png",
                                          filetypes=[("PNG image", "*.png")], initialfile="cleaning-robots-v0.png")
        if path:
            try:
                self.frame.save(path)
            except OSError as exc:
                messagebox.showerror("Save failed", str(exc), parent=self.root)

    def close(self):
        self.pause()
        self.env.close()
        self.root.update_idletasks()
        self.root.destroy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--algorithm", choices=["a2c", "dqn", "ppo", "sac", "trpo"])
    parser.add_argument("--model_path", type=Path)
    args = parser.parse_args(argv)
    if bool(args.algorithm) != bool(args.model_path):
        parser.error("--algorithm and --model_path must be provided together")
    if args.model_path is not None and not args.model_path.is_file():
        parser.error(f"Model not found: {args.model_path}")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    initial_config = None
    standalone_model = False
    if args.model_path is not None:
        # Checkpoint folders may contain only the model while results.json is
        # stored in the experiment directory (e.g. best_model/../results.json).
        for result_file in (args.model_path.parent / "results.json",
                            args.model_path.parent.parent / "results.json"):
            if not result_file.is_file():
                continue
            try:
                result_data = json.loads(result_file.read_text(encoding="utf-8"))
                saved_config = result_data.get("environment_config", result_data.get("config"))
                if isinstance(saved_config, dict):
                    initial_config = saved_config
                    standalone_model = (
                        result_data.get("runner") == "standalone_kaggle"
                        or ("experiment" in result_data and "environment_config" in result_data)
                    )
                    break
            except (OSError, json.JSONDecodeError, TypeError):
                continue
    root = tk.Tk()
    try:
        PolicyViewer(root, args.seed, args.algorithm, args.model_path, initial_config, standalone_model)
    except Exception:
        root.destroy()
        raise
    root.mainloop()
    return 0


if __name__ == "__main__":
    main()
