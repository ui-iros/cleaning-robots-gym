"""Rendering and viewer checks; run with the video extra installed."""

import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import gymnasium as gym
import numpy as np
import cleaning_robots_gym


class RenderingTests(unittest.TestCase):
    def setUp(self):
        try:
            import pygame  # noqa: F401
        except ImportError:
            self.skipTest("Install the video extra for rendering checks")
        self.env = gym.make("CleaningRobots-v0", render_mode="rgb_array")
        self.env.reset(seed=12345)
        self.addCleanup(self.env.close)

    def test_observation_order_is_unchanged(self):
        base = self.env.unwrapped
        state = base._current_state
        row, col = state.robot_pos
        positions = [(row, col), (row - 1, col), (row, col + 1),
                     (row + 1, col), (row, col - 1), (row - 1, col - 1),
                     (row - 1, col + 1), (row + 1, col + 1), (row + 1, col - 1)]
        self.assertEqual(base._adjacent_status_vector(state),
                         [base._cell_status(pos, state) for pos in positions])

    def test_local_outline_at_corner_edge_and_interior(self):
        base = self.env.unwrapped
        initial = base._current_state
        for pos in [(1, 1), (1, 4), (4, 4), (7, 7)]:
            with self.subTest(pos=pos):
                base._current_state = base._make_state(pos, initial.battery, initial.dirt, initial.obstacles)
                state = base._current_state
                observation = base._state_to_obs(state).copy()
                frame = self.env.render()
                self.assertEqual(frame.dtype, np.uint8)
                self.assertEqual(frame.shape[2], 3)
                # The dashed boundary follows the clipped 3x3 neighborhood.
                top = 120 + (max(1, pos[0] - 1) - 1) * 76 + 2
                left = 48 + (max(1, pos[1] - 1) - 1) * 76 + 2
                right = 48 + min(7, pos[1] + 1) * 76 - 2
                outline = np.all(frame[top, left:right] == (45, 105, 170), axis=-1)
                self.assertGreater(np.count_nonzero(outline), 10)
                self.assertLess(np.count_nonzero(outline), right - left)
                self.assertEqual(base._current_state, state)
                np.testing.assert_array_equal(base._state_to_obs(state), observation)

    def test_rendering_does_not_change_rollout(self):
        baseline = gym.make("CleaningRobots-v0")
        self.addCleanup(baseline.close)
        baseline.reset(seed=12345)
        for action in [0, 1, 2, 3, 4, 5, 6] * 4:
            self.env.render()
            observed = self.env.step(action)
            expected = baseline.step(action)
            np.testing.assert_array_equal(observed[0], expected[0])
            self.assertEqual(observed[1:4], expected[1:4])
            self.assertEqual(self.env.unwrapped._current_state, baseline.unwrapped._current_state)

    def test_small_large_and_rectangular_grids_render(self):
        for rows, cols in [(2, 2), (2, 20), (20, 2), (20, 20)]:
            with self.subTest(rows=rows, cols=cols):
                env = gym.make("CleaningRobots-v0", render_mode="rgb_array", config={
                    "grid_rows": rows, "grid_cols": cols,
                    "obstacle": {"mode": "fixed", "count": 0, "positions": []}})
                try:
                    env.reset(seed=2)
                    frame = env.render()
                    self.assertLessEqual(frame.shape[1], 1050)
                    self.assertLessEqual(frame.shape[0], 900)
                    self.assertGreater(np.ptp(frame), 0)
                finally:
                    env.close()


class TkinterViewerTests(unittest.TestCase):
    def setUp(self):
        try:
            import tkinter as tk
            import pygame  # noqa: F401
            from PIL import ImageTk  # noqa: F401
        except ImportError:
            self.skipTest("Tkinter and the video extra are required")
        try:
            self.root = tk.Tk()
        except tk.TclError:
            self.skipTest("No Tk display is available")
        self.root.withdraw()
        from cleaning_robots_gym.viewer import PolicyViewer

        self.viewer = PolicyViewer(self.root)
        self.addCleanup(self.viewer.close)

    def test_controls_and_horizon(self):
        view = self.viewer
        view.action.set("Charge")
        view.step_once()
        self.assertEqual(view.env.unwrapped._step_count, 1)
        view.toggle()
        self.assertTrue(view.running)
        self.assertIsNotNone(view.timer)
        view.pause()
        self.assertIsNone(view.timer)
        view.env.unwrapped._step_count = 499
        view.step_once()
        self.assertTrue(view.finished)
        self.assertTrue(view.step_button.instate(["disabled"]))
        view.reset()
        self.assertFalse(view.finished)
        self.assertEqual(view.env.unwrapped._step_count, 0)

    def test_action_names_and_controller_label(self):
        view = self.viewer
        self.assertEqual(view.source.get(), "Random policy")
        view.action.set("South")
        view.refresh()
        self.assertEqual(view.env.unwrapped.render_source, "Manual control")
        view.step_once()
        self.assertEqual(view.env.unwrapped._last_action_name, "S")
        view.action.set("Policy")
        view.refresh()
        self.assertEqual(view.source.get(), "Random policy")

    def test_resize_preserves_frame_and_controls(self):
        self.root.deiconify()
        for geometry in ("760x620", "1280x900"):
            self.root.geometry(geometry)
            self.root.update()
            view = self.viewer
            view.paint()
            self.assertLessEqual(view.photo.width(), view.canvas.winfo_width())
            self.assertLessEqual(view.photo.height(), view.canvas.winfo_height())
            self.assertEqual(len(view.canvas.find_withtag("frame")), 1)
            self.assertLess(view.step_button.winfo_rootx() + view.step_button.winfo_width(),
                            self.root.winfo_rootx() + self.root.winfo_width())

    def test_random_custom_and_return_to_benchmark(self):
        view = self.viewer
        view.layout_mode.set("Random layout")
        view.rows.set(9)
        view.cols.set(12)
        view.obstacle_count.set(15)
        view.seed_value.set(50)
        view.apply_layout()
        self.assertEqual(view.env.unwrapped.grid_rows, 9)
        first = view.env.unwrapped.obstacles
        view.reset()
        self.assertEqual(view.env.unwrapped.obstacles, first)
        view.step_once()
        view.layout_mode.set("Custom layout")
        view.apply_custom(4, 5, (4, 1), [(2, 3)])
        self.assertEqual(view.env.unwrapped._step_count, 0)
        self.assertEqual(view.env.unwrapped.dock_pos, (4, 1))
        view.layout_mode.set("Journal benchmark")
        view.apply_layout()
        self.assertEqual(view.env.unwrapped.grid_rows, 7)
        self.assertEqual(view.env.unwrapped.grid_cols, 7)
        self.assertEqual(len(view.env.unwrapped.obstacles), 5)

    def test_invalid_apply_preserves_running_environment(self):
        view = self.viewer
        original = view.env
        with self.assertRaises(ValueError):
            view.apply_custom(3, 3, (1, 1), [(1, 2), (2, 1)])
        self.assertIs(view.env, original)
        view.step_once()
        self.assertEqual(view.env.unwrapped._step_count, 1)

    def test_editor_click_dock_erase_and_validation(self):
        from cleaning_robots_gym.viewer import LayoutEditor

        applied = []
        editor = LayoutEditor(self.root, 3, 3, (1, 1), [], lambda dock, obstacles: applied.append((dock, obstacles)))
        size = editor.cell_size
        def click(row, col):
            editor.click(SimpleNamespace(x=28 + (col - 1) * size + size // 2,
                                         y=28 + (row - 1) * size + size // 2))
        click(2, 2)
        self.assertIn((2, 2), editor.obstacles)
        editor.tool.set("Dock")
        click(2, 2)
        self.assertEqual(editor.dock, (2, 2))
        self.assertNotIn((2, 2), editor.obstacles)
        editor.tool.set("Obstacle")
        click(3, 3)
        editor.tool.set("Erase")
        click(3, 3)
        self.assertNotIn((3, 3), editor.obstacles)
        editor.obstacles = {(1, 2), (2, 1)}
        editor.dock = (1, 1)
        with patch("cleaning_robots_gym.viewer.messagebox.showerror") as error:
            editor.apply()
            error.assert_called_once()
        self.assertFalse(applied)
        editor.clear()
        editor.apply()
        self.assertEqual(applied, [((1, 1), ())])

    def test_configuration_round_trip(self):
        view = self.viewer
        view.layout_mode.set("Custom layout")
        view.apply_custom(5, 6, (5, 1), [(2, 3), (4, 4)])
        expected = view.env.unwrapped.config
        expected_obs = view.obs.copy()
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "layout.json")
            with patch("cleaning_robots_gym.viewer.filedialog.asksaveasfilename", return_value=path):
                view.save_config()
            view.layout_mode.set("Journal benchmark")
            view.apply_layout()
            with patch("cleaning_robots_gym.viewer.filedialog.askopenfilename", return_value=path):
                view.load_config()
        self.assertEqual(view.applied_mode, "Custom layout")
        self.assertEqual(view.env.unwrapped.config, expected)
        np.testing.assert_array_equal(view.obs, expected_obs)

    def test_policy_adapters_survive_layout_change(self):
        view = self.viewer
        # Stub inference exercises the real observation/action adapters without training.
        for algorithm in ("ppo", "sac"):
            with self.subTest(algorithm=algorithm):
                view.algorithm = algorithm
                action = np.array([0.0], dtype=np.float32) if algorithm == "sac" else np.array(4)
                view.model = SimpleNamespace(predict=lambda obs, deterministic: (action, None))
                view.policy_label = f"{algorithm.upper()} policy"
                view.apply_custom(5, 6, (1, 1), [(3, 3)])
                self.assertTrue(view.env.observation_space.contains(view.obs))
                self.assertGreaterEqual(float(view.obs.min()), -1)
                self.assertLessEqual(float(view.obs.max()), 1)
                view.action.set("Policy")
                view.step_once()
                self.assertEqual(view.env.unwrapped._step_count, 1)
                self.assertEqual(view.env.unwrapped._last_action_name, "W" if algorithm == "sac" else "Stay")

    def test_all_toolbar_controls_fit_minimum_window(self):
        self.root.deiconify()
        self.root.geometry("760x620")
        self.root.update()
        setup = self.root.winfo_children()[0]
        for child in setup.winfo_children():
            self.assertTrue(child.winfo_ismapped(), str(child))
            self.assertGreater(child.winfo_width(), 25)
            self.assertLessEqual(child.winfo_rootx() + child.winfo_width(),
                                 self.root.winfo_rootx() + self.root.winfo_width())


if __name__ == "__main__":
    unittest.main()
