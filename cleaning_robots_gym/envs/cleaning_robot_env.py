from __future__ import annotations

from dataclasses import dataclass
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import os

import gymnasium as gym
import numpy as np
from gymnasium import error, spaces
from gymnasium.envs.registration import register, registry
from cleaning_robots_gym.utils.config import load_env_config
from cleaning_robots_gym.utils.layouts import coordinate, grid_size, random_layout, validate_layout

Coord = Tuple[int, int]
ConfigDict = Dict[str, Any]

ENV_CONFIG_MAP = {
    "CleaningRobots-v0": "cleaning_robots_v0",
}


@dataclass(frozen=True)
class State:
    robot_pos: Coord
    battery: float
    dirt: Tuple[float, ...]
    obstacles: Tuple[Coord, ...]
    is_failure: bool = False


def _deep_merge(base: ConfigDict, override: Optional[ConfigDict]) -> ConfigDict:
    merged = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def register_env_variant(env_id: str, config_name: str) -> None:
    if env_id in registry:
        return
    register(
        id=env_id,
        entry_point="cleaning_robots_gym.envs.cleaning_robot_env:CleaningRobotEnv",
        kwargs={"config_name": config_name},
        max_episode_steps=500,
        order_enforce=False,
        disable_env_checker=True,
    )


def ensure_env_registered() -> None:
    for env_id, config_name in ENV_CONFIG_MAP.items():
        register_env_variant(env_id, config_name)


class CleaningRobotEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array", "ansi"], "render_fps": 8}

    ACTIONS = ["N", "S", "E", "W", "Clean", "Charge"]
    ACTION_LABELS = {"N": "North", "S": "South", "E": "East", "W": "West",
                     "Clean": "Clean", "Charge": "Charge"}
    MOVE_ACTIONS = {"N", "S", "E", "W"}
    LOCAL_OFFSETS = ((0, 0), (-1, 0), (0, 1), (1, 0), (0, -1),
                     (-1, -1), (-1, 1), (1, 1), (1, -1))
    STATUS_BLOCKED = 0
    STATUS_DOCK = 1
    STATUS_CLEAN = 2

    def __init__(
        self,
        config: Optional[ConfigDict] = None,
        config_name: Optional[str] = None,
        config_path: Optional[str | Path] = None,
        render_mode: Optional[str] = None,
    ):
        if render_mode is not None and render_mode not in self.metadata.get("render_modes", []):
            raise ValueError(
                f"Invalid render_mode '{render_mode}'. "
                f"Supported modes: {self.metadata.get('render_modes', [])}"
            )
        self.render_mode = render_mode
        self.render_source = "External controller"
        self.render_layout = "Custom layout" if config is not None or config_path is not None else "Journal benchmark"

        base_config = load_env_config(config_name=config_name, config_path=config_path)
        self.config = _deep_merge(base_config, config)
        if not isinstance(self.config.get("obstacle", {}), dict):
            raise ValueError("Obstacle configuration must be a mapping.")
        if self.config.get("obstacle", {}).get("mode") in ("random", "sampled"):
            self.render_layout = "Random layout"

        self.grid_rows, self.grid_cols = grid_size(self.config["grid_rows"], self.config["grid_cols"])
        self.battery_capacity = int(self.config.get("battery_capacity", 100))
        self.dirt_mode = str(self.config.get("dirt_mode", "discrete"))
        if self.dirt_mode not in {"discrete", "continuous"}:
            raise ValueError("dirt_mode must be 'discrete' or 'continuous'.")
        self.dmax = float(self.config.get("dmax", 1.0))
        self.continuous_battery = bool(self.config.get("continuous_battery", self.dirt_mode == "continuous"))
        self.charge_amount = int(self.config.get("charge_amount", 5))
        self._max_steps = int(self.config.get("max_steps", 500))
        self.random_seed = int(self.config.get("random_seed", 12345))

        self.cells: List[Coord] = [
            (x, y) for x in range(1, self.grid_rows + 1) for y in range(1, self.grid_cols + 1)
        ]
        self.cell_to_idx: Dict[Coord, int] = {cell: idx for idx, cell in enumerate(self.cells)}

        dock_cfg = self.config.get("dock_position", [1, 1])
        self.dock_pos = coordinate(dock_cfg, self.grid_rows, self.grid_cols)
        if self.dock_pos not in self.cells:
            raise ValueError(f"dock_position {self.dock_pos} is outside the grid.")

        self._random_obstacles = False
        self.possible_obstacle_sets = self._build_possible_obstacle_sets(self.config.get("obstacle", {}))
        self.obstacles = self.possible_obstacle_sets[0]
        self._set_episode_obstacles(self.obstacles)

        self.p_move = float(self.config.get("p_move", 0.9))
        dirt_cfg = self.config.get("dirt_dynamics", {})
        self.rho = np.array(
            [
                float(dirt_cfg.get("rho0", self.config.get("rho0", 0.20))),
                float(dirt_cfg.get("rho1", self.config.get("rho1", 0.10))),
                float(dirt_cfg.get("rho2", self.config.get("rho2", 0.05))),
                0.0,
            ],
            dtype=float,
        )
        self.rho = np.clip(self.rho, 0.0, 1.0)
        # self.rho = np.zeros_like(self.rho)

        reward_cfg = self.config.get("rewards", {})
        self.move_cost = float(reward_cfg.get("move_cost", 1.0))
        self.clean_cost = float(reward_cfg.get("clean_cost", 2.0))
        self.waste_penalty = float(reward_cfg.get("waste_penalty", 4.0))
        self.dock_clean_penalty = float(reward_cfg.get("dock_clean_penalty", 8.0))
        self.charge_cost = float(reward_cfg.get("charge_cost", 1.0))
        self.full_charge_penalty = float(reward_cfg.get("full_charge_penalty", 5.0))
        self.away_charge_penalty = float(reward_cfg.get("away_charge_penalty", 10.0))
        self.clean_rewards = {
            1: float(reward_cfg.get("alpha_1", 8.0)),
            2: float(reward_cfg.get("alpha_2", 12.0)),
            3: float(reward_cfg.get("alpha_3", 16.0)),
        }
        self.charge_reward_scale = float(reward_cfg.get("alpha_charge", 0.8))
        self.global_clean_reward_scale = float(reward_cfg.get("alpha_global", 0.0))
        self.low_battery_threshold = int(reward_cfg.get("low_battery_threshold", 25))
        self.reloc_penalty = float(reward_cfg.get("reloc_penalty", reward_cfg.get("reset_penalty", 300.0)))
        self.return_weight = float(reward_cfg.get("lambda_return", 2.0))
        self.visible_dirt_reward = float(reward_cfg.get("visible_dirt_reward", 0.0))
        self.center_exploration_reward = float(reward_cfg.get("center_exploration_reward", 0.0))
        self.nearby_dirt_reward = float(reward_cfg.get("nearby_dirt_reward", 0.0))
        self.battery_return_margin = float(reward_cfg.get("battery_return_margin", 0.0))
        self.emergency_return_penalty = float(reward_cfg.get("emergency_return_penalty", 0.0))
        self.unvisited_cell_reward = float(reward_cfg.get("unvisited_cell_reward", 0.0))
        self.unfinished_dirt_penalty = float(reward_cfg.get("unfinished_dirt_penalty", 0.0))
        self.leave_dirty_penalty = float(reward_cfg.get("leave_dirty_penalty", 0.0))
        self.terminate_on_clean = bool(self.config.get("terminate_on_clean", False))
        self.clean_amount = float(self.config.get("clean_amount", 0.25 if self.dirt_mode == "continuous" else 1.0))
        self.dirt_increment_mean = float(self.config.get("dirt_increment_mean", 0.0))
        self.dirt_weights = {
            "clean": float(self.config.get("dirt_weight_clean", 0.0)),
            "low": float(self.config.get("dirt_weight_low", 1.0)),
            "medium": float(self.config.get("dirt_weight_medium", 1.5)),
            "high": float(self.config.get("dirt_weight_high", 2.0)),
        }
        q_cfg = self.config.get("initial_dirt_probs")
        if q_cfg:
            q = np.array([q_cfg.get(f"q{i}", 0.0) for i in range(4)], dtype=float)
            q_sum = float(np.sum(q))
            self.initial_dirt_probs = (q / q_sum) if q_sum > 0 else np.full(4, 0.25)
        else:
            self.initial_dirt_probs = np.full(4, 0.25)

        self.observation_space = self._build_observation_space()
        self.action_space = spaces.Discrete(len(self.ACTIONS))

        self._current_state: Optional[State] = None
        self._step_count = 0
        self._transition_cache: Dict[Tuple[State, str], List[Tuple[float, State, float]]] = {}
        self._window = None
        self._window_size = None
        self._clock = None
        self._font = None
        self._small_font = None
        self._title_font = None
        self._mono_font = None
        self._pygame = None
        self._previous_robot_pos: Optional[Coord] = None
        self._previous_battery: Optional[int] = None
        self._previous_step_count: Optional[int] = None
        self._last_action_name: Optional[str] = None
        self._last_reward = 0.0
        self._episode_return = 0.0
        self._last_manual_reset = False
        self._last_boom_pos: Optional[Coord] = None
        self._last_move_case = "none"
        self._last_collision_pos: Optional[Coord] = None
        self._visited_cells: set[Coord] = set()

    def _build_possible_obstacle_sets(self, obstacle_cfg: ConfigDict) -> List[Tuple[Coord, ...]]:
        mode = obstacle_cfg.get("mode", "sampled")
        count = obstacle_cfg.get("count", 1)
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or not 0 <= count < len(self.cells):
            raise ValueError("Obstacle count must be between zero and grid area minus one.")
        self._obstacle_count = count
        if mode == "fixed":
            if "positions" in obstacle_cfg:
                layouts = [tuple(tuple(pos) for pos in obstacle_cfg["positions"])]
            else:
                layouts = [(tuple(obstacle_cfg.get("position", [self.grid_rows, self.grid_cols])),)]
        elif mode in ("sampled", "random"):
            if mode == "sampled" and "layouts" in obstacle_cfg:
                layouts = [tuple(tuple(pos) for pos in layout) for layout in obstacle_cfg["layouts"]]
            elif mode == "sampled" and "positions" in obstacle_cfg and count == 1:
                layouts = [(tuple(pos),) for pos in obstacle_cfg["positions"]]
            else:
                self._random_obstacles = True
                # Initialization is independent of the episode RNG used at reset.
                return [random_layout(self.grid_rows, self.grid_cols, self.dock_pos,
                                      count, np.random.default_rng(self.random_seed))]
        else:
            raise ValueError(f"Unsupported obstacle mode: {mode}")

        valid_layouts: List[Tuple[Coord, ...]] = []
        for layout in layouts:
            unique = validate_layout(self.grid_rows, self.grid_cols, self.dock_pos, layout)
            if len(unique) != len(layout):
                raise ValueError("Obstacle positions in one layout must be unique.")
            if len(unique) != count and mode == "sampled":
                raise ValueError(f"Expected {count} obstacles, got {len(unique)}.")
            for position in unique:
                if position == self.dock_pos:
                    raise ValueError("Obstacle cannot overlap with dock.")
                if position not in self.cells:
                    raise ValueError(f"Obstacle position {position} is outside the grid.")
            valid_layouts.append(unique)
        if not valid_layouts:
            raise ValueError("At least one obstacle layout must be provided.")
        return valid_layouts

    def _build_observation_space(self) -> spaces.Box:
        local_view_size = 9
        local_low = [-2] * local_view_size if self.dirt_mode == "continuous" else [0] * local_view_size
        local_high = [self.dmax] * local_view_size if self.dirt_mode == "continuous" else [5] * local_view_size
        # Nine fixed-size coarse dirt-sector and two transfer-safety features
        # are appended below.
        # They summarize global dirt without exposing a grid-sized map.
        low = [0, 0, 0] + local_low + [0] * 9 + [0, 0] + [0, -1] + [-3, -3]
        # Position is represented relative to the grid dimensions so a policy
        # trained on one grid size sees the same [0, 1] range at deployment.
        high = [1, 1, self.battery_capacity] + local_high + [1] * 9 + [1, 1] + [1, 1] + [3, 3]
        return spaces.Box(
            low=np.array(low, dtype=np.float32),
            high=np.array(high, dtype=np.float32),
            dtype=np.float32,
        )

    def _set_episode_obstacles(self, obstacles: Tuple[Coord, ...]) -> None:
        self.obstacles = tuple(sorted(obstacles))
        self.obstacle_set = set(self.obstacles)
        self.traversable_cells = [cell for cell in self.cells if cell not in self.obstacle_set]
        self.variable_cells = [cell for cell in self.cells if cell != self.dock_pos and cell not in self.obstacle_set]

    def _make_state(
        self,
        robot_pos: Coord,
        battery: float,
        dirt: Tuple[float, ...],
        obstacles: Optional[Tuple[Coord, ...]] = None,
        is_failure: bool = False,
    ) -> State:
        if is_failure:
            return self._failure_state()
        obstacles = self.obstacles if obstacles is None else tuple(sorted(obstacles))
        obstacle_set = set(obstacles)
        if robot_pos not in self.cells:
            raise ValueError(f"Robot position {robot_pos} is outside the grid.")
        if robot_pos in obstacle_set:
            raise ValueError("Robot cannot overlap with obstacle.")
        if len(dirt) != len(self.cells):
            raise ValueError("Dirt tuple length must match number of grid cells.")

        dirt_list = list(dirt)
        dirt_list[self.cell_to_idx[self.dock_pos]] = 0
        for obstacle in obstacles:
            dirt_list[self.cell_to_idx[obstacle]] = 0

        return State(
            robot_pos=robot_pos,
            battery=float(np.clip(battery, 0, self.battery_capacity)),
            dirt=tuple(float(level) for level in dirt_list) if self.dirt_mode == "continuous"
            else tuple(int(level) for level in dirt_list),
            obstacles=obstacles,
            is_failure=False,
        )

    @staticmethod
    def _failure_state() -> State:
        return State((0, 0), 0, tuple(), tuple(), True)

    def _is_inside(self, coord: Coord) -> bool:
        x, y = coord
        return 1 <= x <= self.grid_rows and 1 <= y <= self.grid_cols

    def enumerate_all_states(self) -> List[State]:
        if self._random_obstacles:
            raise ValueError("Exact state enumeration requires fixed or explicitly listed layouts.")
        all_states: List[State] = []
        for obstacles in self.possible_obstacle_sets:
            obstacle_set = set(obstacles)
            traversable = [cell for cell in self.cells if cell not in obstacle_set]
            variable = [cell for cell in self.cells if cell != self.dock_pos and cell not in obstacle_set]
            for robot_pos in traversable:
                for battery in range(self.battery_capacity + 1):
                    for dirt_levels in np.ndindex(*(4 for _ in variable)):
                        dirt = [0] * len(self.cells)
                        for cell, level in zip(variable, dirt_levels):
                            dirt[self.cell_to_idx[cell]] = int(level)
                        all_states.append(self._make_state(robot_pos, battery, tuple(dirt), obstacles))
        return all_states

    def _state_to_obs(self, state: State) -> np.ndarray:
        if state.is_failure:
            return np.zeros(self.observation_space.shape, dtype=np.float32)

        x, y = state.robot_pos
        z = self._adjacent_status_vector(state)
        sectors = self._coarse_dirt_summary(state)
        dirt_centroid = self._dirt_centroid(state)
        dock_distance = self._shortest_path_distance(state.robot_pos)
        distance_fraction = min(
            1.0,
            dock_distance / max((self.grid_rows - 1) + (self.grid_cols - 1), 1),
        )
        battery_margin = float(
            np.clip((state.battery - dock_distance) / max(self.battery_capacity, 1), -1.0, 1.0)
        )
        rd_x, rd_y = self._scaled_relative_dock_distance(state.robot_pos)
        row = (x - 1) / max(self.grid_rows - 1, 1)
        col = (y - 1) / max(self.grid_cols - 1, 1)
        return np.array(
            [row, col, state.battery, *z, *sectors, *dirt_centroid,
             distance_fraction, battery_margin, rd_x, rd_y],
            dtype=np.float32,
        )

    def _coarse_dirt_summary(self, state: State) -> List[float]:
        """Return a fixed 3x3 global dirt summary for size-agnostic transfer.

        Each feature is the mean normalized dirt level in a spatial sector.
        The feature count is independent of the grid dimensions, so a policy
        trained on 7x7 can consume observations from larger grids without a
        grid-sized map or an auxiliary reward term.
        """
        # Max dirt is more useful than an average for exploration: one dirty
        # cell must remain visible even when its sector is mostly clean.
        maxima = np.zeros((3, 3), dtype=np.float32)
        denominator = max(self.dmax if self.dirt_mode == "continuous" else 3.0, 1e-9)
        obstacle_set = set(state.obstacles)
        for row, col in self.variable_cells:
            if (row, col) in obstacle_set:
                continue
            sector_row = min(2, int((row - 1) * 3 / max(self.grid_rows, 1)))
            sector_col = min(2, int((col - 1) * 3 / max(self.grid_cols, 1)))
            level = float(state.dirt[self.cell_to_idx[(row, col)]]) / denominator
            maxima[sector_row, sector_col] = max(maxima[sector_row, sector_col], level)
        return maxima.reshape(-1).tolist()

    def _dirt_centroid(self, state: State) -> List[float]:
        """Return normalized row/column centroid of remaining dirt."""
        weighted = np.zeros(2, dtype=np.float32)
        total = 0.0
        for row, col in self.variable_cells:
            amount = max(0.0, float(state.dirt[self.cell_to_idx[(row, col)]]))
            weighted += amount * np.array(
                [(row - 1) / max(self.grid_rows - 1, 1),
                 (col - 1) / max(self.grid_cols - 1, 1)], dtype=np.float32
            )
            total += amount
        if total <= 0.0:
            return [0.0, 0.0]
        return (weighted / total).tolist()

    def _adjacent_status_vector(self, state: State) -> List[int]:
        x, y = state.robot_pos
        positions = [(x + dx, y + dy) for dx, dy in self.LOCAL_OFFSETS]
        return [self._cell_status(pos, state) for pos in positions]

    def _cell_status(self, pos: Coord, state: State) -> int:
        if not self._is_inside(pos) or pos in set(state.obstacles):
            return -1 if self.dirt_mode == "continuous" else self.STATUS_BLOCKED
        if pos == self.dock_pos:
            return -2 if self.dirt_mode == "continuous" else self.STATUS_DOCK
        if self.dirt_mode == "continuous":
            return float(state.dirt[self.cell_to_idx[pos]])
        return self.STATUS_CLEAN + int(state.dirt[self.cell_to_idx[pos]])

    def _scaled_relative_dock_distance(self, pos: Coord) -> Tuple[int, int]:
        dx = self.dock_pos[0] - pos[0]
        dy = self.dock_pos[1] - pos[1]
        return (
            self._scale_relative_distance(dx, max(self.grid_rows - 1, 1)),
            self._scale_relative_distance(dy, max(self.grid_cols - 1, 1)),
        )

    @staticmethod
    def _scale_relative_distance(delta: int, denominator: int) -> int:
        if delta == 0:
            return 0
        return int(np.sign(delta) * np.ceil(3.0 * abs(delta) / denominator))

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        if seed is not None:
            super().reset(seed=seed)
        elif getattr(self, "np_random", None) is None:
            super().reset(seed=self.random_seed)

        if self._random_obstacles:
            obstacles = random_layout(self.grid_rows, self.grid_cols, self.dock_pos,
                                      self._obstacle_count, self.np_random)
            self._transition_cache.clear()
        else:
            obstacles = self.possible_obstacle_sets[int(self.np_random.integers(0, len(self.possible_obstacle_sets)))]
        self._set_episode_obstacles(obstacles)

        if "initial_battery" in self.config:
            battery = float(np.clip(self.config["initial_battery"], 0, self.battery_capacity))
        else:
            battery = float(self.np_random.uniform(0.0, self.battery_capacity)) if self.continuous_battery else int(self.np_random.integers(0, self.battery_capacity + 1))
        dirt = [0] * len(self.cells)
        fixed_dirt = self.config.get("initial_dirt_levels")
        if fixed_dirt is not None:
            for entry in fixed_dirt:
                if len(entry) != 3:
                    raise ValueError("initial_dirt_levels entries must be [row, column, level].")
                cell = (int(entry[0]), int(entry[1]))
                if cell not in self.variable_cells:
                    raise ValueError(f"Initial dirt cell must be cleanable: {cell}")
                upper = self.dmax if self.dirt_mode == "continuous" else 3
                dirt[self.cell_to_idx[cell]] = float(np.clip(entry[2], 0, upper))
        elif self.dirt_mode == "continuous":
            for cell in self.variable_cells:
                dirt[self.cell_to_idx[cell]] = float(self.np_random.uniform(0.0, self.dmax))
        else:
            for cell in self.variable_cells:
                dirt[self.cell_to_idx[cell]] = int(self.np_random.choice([0, 1, 2, 3], p=self.initial_dirt_probs))

        self._current_state = self._make_state(self.dock_pos, battery, tuple(dirt), self.obstacles)
        self._visited_cells = {self.dock_pos}
        self._step_count = 0
        self._previous_robot_pos = None
        self._previous_battery = None
        self._previous_step_count = None
        self._last_action_name = None
        self._last_reward = 0.0
        self._episode_return = 0.0
        self._last_manual_reset = False
        self._last_boom_pos = None
        self._last_move_case = "none"
        self._last_collision_pos = None
        if self.render_mode == "human":
            self.render()
        return self._state_to_obs(self._current_state), {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        if self._current_state is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        if not isinstance(action, (int, np.integer)):
            raise TypeError(f"Action must be int, got {type(action)}")
        if action < 0 or action >= len(self.ACTIONS):
            raise ValueError(f"Invalid action {action}. Must be in [0, {len(self.ACTIONS) - 1}]")

        action_name = self.ACTIONS[int(action)]
        previous_state = self._current_state
        self._previous_battery = previous_state.battery
        self._previous_step_count = self._step_count
        next_state, reward, manual_reset, boom_pos, move_case, collision_pos = self._step_mpi(self._current_state, action_name)
        self._current_state = next_state
        if not next_state.is_failure:
            self._set_episode_obstacles(next_state.obstacles)
            if next_state.robot_pos in self.variable_cells:
                self._visited_cells.add(next_state.robot_pos)
        self._step_count += 1
        self._previous_robot_pos = None if previous_state.is_failure else previous_state.robot_pos
        self._last_action_name = action_name
        self._last_reward = float(reward)
        self._episode_return += float(reward)
        self._last_manual_reset = bool(manual_reset)
        self._last_boom_pos = boom_pos
        self._last_move_case = move_case
        self._last_collision_pos = collision_pos

        terminated = next_state.is_failure or (
            self.terminate_on_clean
            and not next_state.is_failure
            and sum(next_state.dirt) == 0
        )
        truncated = self._step_count >= self._max_steps
        info = {
            "requested_action": action_name,
            "action": action_name,
            "state": next_state,
            "battery": next_state.battery,
            "total_dirt": sum(next_state.dirt) if not next_state.is_failure else 0,
            "at_dock": next_state.robot_pos == self.dock_pos if not next_state.is_failure else False,
            "obstacles": list(next_state.obstacles) if not next_state.is_failure else [],
            "battery_depleted": bool(manual_reset),
            "manual_reset": bool(manual_reset),
            "move_case": move_case,
            "collision_pos": collision_pos,
            "global_clean_reward": self._global_clean_reward(previous_state, next_state),
        }
        if self.render_mode == "human":
            self.render()
        return self._state_to_obs(next_state), reward, terminated, truncated, info

    def _step_mpi(self, state: State, action: str) -> Tuple[State, float, bool, Optional[Coord], str, Optional[Coord]]:
        if state.is_failure:
            return self._failure_state(), 0.0, False, None, "none", None

        battery_after = self._next_battery(state, action)
        clean_dirt = self._apply_cleaning(state.dirt, state.robot_pos, action, state.obstacles)
        dirt_next = self._sample_dirt_spontaneous_evolution(clean_dirt, state.obstacles)

        movement_outcomes = self._movement_outcomes(state.robot_pos, action, state.obstacles)
        move_probs = np.array([prob for prob, _, _ in movement_outcomes], dtype=float)
        move_probs /= move_probs.sum()
        move_idx = int(self.np_random.choice(len(movement_outcomes), p=move_probs))
        _, next_pos, move_case = movement_outcomes[move_idx]
        collision_pos = self._target_for_action(state.robot_pos, action) if move_case == "bump" else None

        manual_reset = (battery_after == 0) and (next_pos != self.dock_pos)
        boom_pos = next_pos if manual_reset else None
        final_pos = self.dock_pos if manual_reset else next_pos
        next_state = self._make_state(final_pos, battery_after, dirt_next, state.obstacles)
        reward = self._reward(
            state=state,
            action=action,
            next_state=next_state,
            move_case=move_case,
            old_distance=self._dock_distance_score(state.robot_pos),
            manual_reset=manual_reset,
            intermediate_dirt=clean_dirt,
        )
        return next_state, float(reward), bool(manual_reset), boom_pos, move_case, collision_pos

    def _get_transition_distribution(self, state: State, action: str) -> List[Tuple[float, State, float]]:
        if state.is_failure:
            return [(1.0, self._failure_state(), 0.0)]

        cache_key = (state, action)
        if cache_key in self._transition_cache:
            return self._transition_cache[cache_key]

        battery_after = self._next_battery(state, action)
        clean_dirt = self._apply_cleaning(state.dirt, state.robot_pos, action, state.obstacles)
        dirt_dist = self._dirt_spontaneous_evolution(clean_dirt, state.obstacles)

        outcomes: List[Tuple[float, State, float]] = []
        old_distance = self._dock_distance_score(state.robot_pos)
        for move_prob, next_pos, move_case in self._movement_outcomes(state.robot_pos, action, state.obstacles):
            for dirt_next, dirt_prob in dirt_dist.items():
                manual_reset = (battery_after == 0) and (next_pos != self.dock_pos)
                final_pos = self.dock_pos if manual_reset else next_pos
                next_state = self._make_state(final_pos, battery_after, dirt_next, state.obstacles)
                reward = self._reward(
                    state=state,
                    action=action,
                    next_state=next_state,
                    move_case=move_case,
                    old_distance=old_distance,
                    manual_reset=manual_reset,
                    intermediate_dirt=clean_dirt,
                )
                outcomes.append((move_prob * dirt_prob, next_state, reward))

        total_prob = sum(prob for prob, _, _ in outcomes)
        result = [(prob / total_prob, next_state, reward) for prob, next_state, reward in outcomes]
        self._transition_cache[cache_key] = result
        return result

    def _next_battery(self, state: State, action: str) -> float:
        if self.continuous_battery:
            move_consumption = float(self.config.get("move_consumption", 1.0))
            clean_consumption = float(self.config.get("clean_consumption", 2.0))
            charge_amount = float(self.config.get("charge_amount", 5.0))
        else:
            move_consumption = 1.0
            clean_consumption = 2.0
            charge_amount = float(self.charge_amount)
        if action == "Charge":
            if state.robot_pos == self.dock_pos:
                return min(state.battery + charge_amount, self.battery_capacity)
            return state.battery
        if action == "Clean":
            return max(state.battery - clean_consumption, 0.0)
        return max(state.battery - move_consumption, 0.0)

    def _movement_outcomes(
        self,
        pos: Coord,
        action: str,
        obstacles: Tuple[Coord, ...],
    ) -> List[Tuple[float, Coord, str]]:
        if action not in self.MOVE_ACTIONS:
            return [(1.0, pos, "none")]

        x, y = pos
        if action == "N":
            target = (x - 1, y)
        elif action == "S":
            target = (x + 1, y)
        elif action == "E":
            target = (x, y + 1)
        else:
            target = (x, y - 1)

        if not self._is_inside(target) or target in set(obstacles):
            return [(1.0, pos, "bump")]
        return [(self.p_move, target, "success"), (1.0 - self.p_move, pos, "slip")]

    def _target_for_action(self, pos: Coord, action: str) -> Coord:
        x, y = pos
        if action == "N":
            return (x - 1, y)
        if action == "S":
            return (x + 1, y)
        if action == "E":
            return (x, y + 1)
        if action == "W":
            return (x, y - 1)
        return pos

    def _apply_cleaning(
        self,
        dirt: Tuple[float, ...],
        robot_pos: Coord,
        action: str,
        obstacles: Tuple[Coord, ...],
    ) -> Tuple[int, ...]:
        if action != "Clean" or robot_pos == self.dock_pos or robot_pos in set(obstacles):
            return dirt
        idx = self.cell_to_idx[robot_pos]
        out = list(dirt)
        if self.dirt_mode == "continuous":
            out[idx] = max(float(out[idx]) - self.clean_amount, 0.0)
        else:
            out[idx] = max(int(out[idx]) - 1, 0)
        return tuple(out)

    def _dirt_spontaneous_evolution(self, dirt: Tuple[float, ...], obstacles: Tuple[Coord, ...]) -> Dict[Tuple[float, ...], float]:
        if self.dirt_mode == "continuous":
            raise NotImplementedError("Exact transition enumeration is unavailable for continuous dirt.")
        dist: Dict[Tuple[int, ...], float] = {dirt: 1.0}
        variable_cells = [cell for cell in self.cells if cell != self.dock_pos and cell not in set(obstacles)]
        for cell in variable_cells:
            idx = self.cell_to_idx[cell]
            next_dist: Dict[Tuple[int, ...], float] = {}
            for current_dirt, prob in dist.items():
                level = int(current_dirt[idx])
                for next_level, trans_prob in self._tile_transition_probs(level).items():
                    mod = list(current_dirt)
                    mod[idx] = next_level
                    mod_t = tuple(mod)
                    next_dist[mod_t] = next_dist.get(mod_t, 0.0) + prob * trans_prob
            dist = next_dist

        final: Dict[Tuple[int, ...], float] = {}
        for current_dirt, prob in dist.items():
            mod = list(current_dirt)
            mod[self.cell_to_idx[self.dock_pos]] = 0
            for obstacle in obstacles:
                mod[self.cell_to_idx[obstacle]] = 0
            mod_t = tuple(mod)
            final[mod_t] = final.get(mod_t, 0.0) + prob
        return final

    def _sample_dirt_spontaneous_evolution(
        self,
        dirt: Tuple[float, ...],
        obstacles: Tuple[Coord, ...],
    ) -> Tuple[float, ...]:
        if self.dirt_mode == "continuous":
            out = list(dirt)
            obstacle_set = set(obstacles)
            for cell in self.variable_cells:
                if cell in obstacle_set or cell == self.dock_pos:
                    continue
                idx = self.cell_to_idx[cell]
                level = float(out[idx])
                if level <= 0.0:
                    weight = self.dirt_weights["clean"]
                elif level < 0.4 * self.dmax:
                    weight = self.dirt_weights["low"]
                elif level < 0.8 * self.dmax:
                    weight = self.dirt_weights["medium"]
                else:
                    weight = self.dirt_weights["high"]
                increment = (
                    self.np_random.exponential(self.dirt_increment_mean) * weight
                    if self.dirt_increment_mean > 0.0 and weight > 0.0 else 0.0
                )
                out[idx] = min(self.dmax, level + increment)
            return tuple(float(x) for x in out)
        obstacle_set = set(obstacles)
        out = list(dirt)
        for cell in self.cells:
            if cell == self.dock_pos or cell in obstacle_set:
                out[self.cell_to_idx[cell]] = 0
                continue
            idx = self.cell_to_idx[cell]
            level = int(out[idx])
            if level in {0, 1, 2} and self.np_random.random() < float(self.rho[level]):
                out[idx] = level + 1
        return tuple(out)

    def _tile_transition_probs(self, level: int) -> Dict[int, float]:
        if level in {0, 1, 2}:
            return {level: 1.0 - float(self.rho[level]), level + 1: float(self.rho[level])}
        return {3: 1.0}

    def _reward(
        self,
        state: State,
        action: str,
        next_state: State,
        move_case: str,
        old_distance: int,
        manual_reset: bool = False,
        intermediate_dirt: Optional[Tuple[float, ...]] = None,
    ) -> float:
        reward = 0.0
        reward += self._global_clean_reward(state, next_state)

        if action in self.MOVE_ACTIONS:
            reward -= self.move_cost
        elif action == "Clean":
            if self.dirt_mode == "continuous" and state.robot_pos != self.dock_pos:
                dirt_before = float(state.dirt[self.cell_to_idx[state.robot_pos]])
                dirt_after_clean = float((intermediate_dirt or state.dirt)[self.cell_to_idx[state.robot_pos]])
                if dirt_before > 0.0:
                    removed = max(0.0, dirt_before - dirt_after_clean)
                    alpha_clean = float(self.config.get("alpha_clean", self.clean_rewards.get(1, 30.0)))
                    reward += alpha_clean * (removed / max(self.dmax, 1e-9)) - self.clean_cost
                else:
                    reward -= self.clean_cost + self.waste_penalty
            elif state.robot_pos == self.dock_pos:
                reward -= self.clean_cost + self.dock_clean_penalty
            else:
                dirt_level = int(state.dirt[self.cell_to_idx[state.robot_pos]])
                if dirt_level > 0:
                    reward += self.clean_rewards[dirt_level] - self.clean_cost
                else:
                    reward -= self.clean_cost + self.waste_penalty
        elif action == "Charge":
            if state.robot_pos == self.dock_pos:
                if state.battery >= self.battery_capacity:
                    reward -= self.charge_cost + self.full_charge_penalty
                else:
                    recovered = min(state.battery + self.charge_amount, self.battery_capacity) - state.battery
                    reward += self.charge_reward_scale * recovered - self.charge_cost
            else:
                reward -= self.charge_cost + self.away_charge_penalty

        if manual_reset or next_state.is_failure:
            reward -= self.reloc_penalty

        # Paper's return-to-dock shaping: when battery is low, reward movement
        # that reduces the scaled dock distance and penalize movement away.
        if not manual_reset and not next_state.is_failure and state.battery <= self.low_battery_threshold:
            new_distance = self._dock_distance_score(next_state.robot_pos)
            reward += self.return_weight * (old_distance - new_distance)

        # Optional exploratory reserve rule: compare battery with the actual
        # obstacle-aware shortest path back to the dock. This is disabled for
        # the paper baseline when battery_return_margin is zero.
        if (
            not manual_reset
            and not next_state.is_failure
            and self.battery_return_margin > 0.0
            and self.emergency_return_penalty > 0.0
            and state.robot_pos != self.dock_pos
        ):
            distance_to_dock = self._shortest_path_distance(state.robot_pos)
            reserve = distance_to_dock + self.battery_return_margin
            if state.battery <= reserve:
                if action == "Clean":
                    reward -= self.emergency_return_penalty
                elif action in self.MOVE_ACTIONS:
                    next_distance = self._shortest_path_distance(next_state.robot_pos)
                    if next_distance > distance_to_dock:
                        reward -= self.emergency_return_penalty

        return float(reward)

    def _global_clean_reward(self, state: State, next_state: State) -> float:
        """Reward change in total dirt across all cleanable cells.

        Dirt is represented by the environment's discrete levels 0..3 in
        this implementation, so the normalization uses D_max=3.  The term
        is based on the transition delta, avoiding a repeated penalty merely
        because a map contains dirt.
        """
        if state.is_failure or next_state.is_failure:
            return 0.0
        cleanable_count = max(1, len(self.variable_cells))
        d_max = self.dmax if self.dirt_mode == "continuous" else 3.0
        dirt_before = float(sum(state.dirt))
        dirt_after = float(sum(next_state.dirt))
        reward = float(
            self.global_clean_reward_scale
            * (dirt_before - dirt_after)
            / (d_max * cleanable_count)
        )
        # Auxiliary completion term grouped with the global-clean component.
        # It is applied at the horizon only and does not change the observation.
        if self._step_count + 1 >= self._max_steps and dirt_after > 0:
            reward -= self.unfinished_dirt_penalty * dirt_after
        return reward

    def _dock_distance_score(self, pos: Coord) -> int:
        rd_x, rd_y = self._scaled_relative_dock_distance(pos)
        return abs(rd_x) + abs(rd_y)

    def _shortest_path_distance(self, start: Coord) -> int:
        """Return obstacle-aware Manhattan path length from start to dock."""
        if start == self.dock_pos:
            return 0
        queue = deque([(start, 0)])
        visited = {start}
        while queue:
            pos, distance = queue.popleft()
            x, y = pos
            for candidate in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if candidate == self.dock_pos:
                    return distance + 1
                if (
                    self._is_inside(candidate)
                    and candidate not in self.obstacle_set
                    and candidate not in visited
                ):
                    visited.add(candidate)
                    queue.append((candidate, distance + 1))
        return self.grid_rows * self.grid_cols

    def _load_pygame(self):
        if self._pygame is not None:
            return self._pygame
        try:
            import pygame
        except ImportError as exc:
            raise error.DependencyNotInstalled(
                "pygame is required for render_mode='human' and render_mode='rgb_array'. "
                "Install it with `pip install pygame`."
            ) from exc
        self._pygame = pygame
        return pygame

    def _render_ansi(self) -> str:
        if self._current_state is None:
            return "Environment not initialized. Call reset() first.\n"

        state = self._current_state
        rows = []
        for row in range(1, self.grid_rows + 1):
            tokens = []
            for col in range(1, self.grid_cols + 1):
                pos = (row, col)
                if pos == state.robot_pos:
                    token = "R"
                elif pos == self.dock_pos:
                    token = "D"
                elif pos in set(state.obstacles):
                    token = "O"
                else:
                    level = int(state.dirt[self.cell_to_idx[pos]])
                    token = "." if level == 0 else str(level)
                tokens.append(token)
            rows.append(" ".join(tokens))
        return (
            "\n".join(rows)
            + f"\nstep={self._step_count} battery={state.battery} "
            + f"total_dirt={sum(state.dirt)}\n"
        )

    def _render_frame(
        self,
        robot_progress: float = 1.0,
        ui_progress: float = 1.0,
        boom_phase: float = 1.0,
        collision_phase: float = 1.0,
        show_home: bool = False,
    ) -> np.ndarray:
        if self._current_state is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")

        pygame = self._load_pygame()
        pygame.init()
        if self._font is None:
            pygame.font.init()
            self._font = pygame.font.SysFont("segoeui", 18, bold=True)
            self._small_font = pygame.font.SysFont("segoeui", 15, bold=True)
            self._title_font = pygame.font.SysFont("segoeui", 24, bold=True)
            self._mono_font = pygame.font.SysFont("consolas", 16, bold=True)

        cell_size = max(28, min(76, 532 // max(self.grid_rows, self.grid_cols)))
        # Cell contents are drawn inside rect.inflate(-9, -9); icon geometry is
        # defined at this size and scaled so the legend reuses the same drawers.
        icon_ref_size = 67
        margin = 24
        header_height = 72
        side_panel_width = 352
        axis_gutter = 24
        grid_width = self.grid_cols * cell_size
        map_width = max(440, grid_width)
        grid_height = self.grid_rows * cell_size
        width = margin * 3 + axis_gutter + map_width + side_panel_width
        # Keep clear breathing room between the two-line dirt scale labels and
        # the controller status at the bottom of the side panel.
        panel_height = 720
        height = margin * 2 + header_height + axis_gutter + max(grid_height + 102, panel_height)
        surface = pygame.Surface((width, height), pygame.SRCALPHA)
        surface.fill((246, 247, 249))

        state = self._current_state
        robot_progress = float(np.clip(robot_progress, 0.0, 1.0))
        ui_progress = float(np.clip(ui_progress, 0.0, 1.0))
        boom_phase = float(np.clip(boom_phase, 0.0, 1.0))
        collision_phase = float(np.clip(collision_phase, 0.0, 1.0))
        colors = {
            "bg": (235, 239, 245),
            "board": (246, 248, 251),
            "tile": (255, 255, 255),
            "tile_alt": (249, 250, 252),
            "tile_seen": (225, 239, 255),
            "grid": (198, 208, 222),
            "text": (17, 24, 39),
            "muted": (67, 79, 97),
            "subtle": (148, 163, 184),
            "dock": (211, 239, 220),
            "dock_line": (34, 113, 74),
            "robot": (38, 46, 56),
            "robot_dark": (12, 18, 25),
            # Reversed magma samples: low dirt is yellow and the highest level is
            # purple.  A soft matching cell tint preserves the map's colour at a
            # glance, while dot density conveys the discrete level.
            "dirt_1": (220, 166, 26),
            "dirt_1_bg": (247, 205, 69),
            "dirt_2": (199, 55, 62),
            "dirt_2_bg": (222, 78, 79),
            "dirt_3": (81, 18, 124),
            "dirt_3_bg": (112, 49, 150),
            "clean": (255, 255, 255),
            "obstacle": (67, 73, 80),
            "obstacle_dot": (71, 85, 105),
            "panel": (255, 255, 255),
            "panel_soft": (248, 250, 252),
            "panel_line": (220, 227, 236),
            "battery": (30, 170, 91),
            "warning": (217, 119, 6),
            "danger": (220, 38, 38),
            "accent": (43, 100, 179),
            "accent_soft": (228, 239, 253),
            # Blue denotes an information boundary rather than map state, so it
            # does not compete with the yellow-to-purple dirt scale.
            "observation": (45, 105, 170),
        }

        def draw_shadow(rect, radius=14, offset=(0, 4), alpha=30):
            shadow = pygame.Surface((rect.width + 10, rect.height + 10), pygame.SRCALPHA)
            shadow_rect = pygame.Rect(5 + offset[0], 5 + offset[1], rect.width, rect.height)
            pygame.draw.rect(shadow, (15, 23, 42, alpha), shadow_rect, border_radius=radius)
            surface.blit(shadow, (rect.left - 5, rect.top - 5))

        def draw_text(text, pos, color=None, font=None, max_width=None):
            font = font or self._small_font
            color = color or colors["text"]
            label = font.render(text, True, color)
            if max_width is not None and label.get_width() > max_width:
                size = (max_width, max(1, round(label.get_height() * max_width / label.get_width())))
                label = pygame.transform.smoothscale(label, size)
            surface.blit(label, pos)

        def draw_centered_text(text, rect, color=None, font=None):
            font = font or self._small_font
            color = color or colors["text"]
            label = font.render(text, True, color)
            surface.blit(label, label.get_rect(center=rect.center))

        def draw_card(rect, title, value, value_color=None, value_y_offset=31):
            pygame.draw.rect(surface, colors["panel_soft"], rect, border_radius=6)
            pygame.draw.rect(surface, colors["panel_line"], rect, width=1, border_radius=6)
            draw_text(title, (rect.left + 12, rect.top + 8), colors["muted"], max_width=rect.width - 24)
            draw_text(value, (rect.left + 12, rect.top + value_y_offset), value_color or colors["text"], self._font, max_width=rect.width - 24)

        def draw_section_label(text, y_pos):
            draw_text(text, (panel.left + 18, y_pos), colors["text"], self._font)
            pygame.draw.line(
                surface,
                colors["panel_line"],
                (panel.left + 18, y_pos + 27),
                (panel.right - 18, y_pos + 27),
                1,
            )

        def draw_pill(rect, text, fill, color):
            pygame.draw.rect(surface, fill, rect, border_radius=rect.height // 2)
            draw_centered_text(text, rect, color, self._small_font)

        def offset(value, rect):
            return int(round(value * rect.width / icon_ref_size))

        def scaled(value, rect, minimum=1):
            return max(minimum, offset(value, rect))

        def draw_battery(center, body_width, outline=None, fill=None):
            outline = outline or colors["dock_line"]
            fill = fill or colors["battery"]
            body_width = max(10, int(body_width))
            body_height = max(6, int(body_width * 0.58))
            nub_width = max(2, int(body_width * 0.12))
            nub_height = max(3, int(body_height * 0.44))
            line = max(1, int(round(body_width / 16)))
            body = pygame.Rect(0, 0, body_width, body_height)
            body.center = (center[0] - nub_width // 2, center[1])
            nub = pygame.Rect(body.right - 1, 0, nub_width + 1, nub_height)
            nub.centery = body.centery
            corner = max(2, body_height // 5)
            pygame.draw.rect(
                surface,
                outline,
                nub,
                border_top_right_radius=max(1, nub_width // 2),
                border_bottom_right_radius=max(1, nub_width // 2),
            )
            pygame.draw.rect(surface, (255, 255, 255), body, border_radius=corner)
            pygame.draw.rect(surface, outline, body, width=line, border_radius=corner)
            charge = body.inflate(-4 * line, -4 * line)
            pygame.draw.rect(surface, fill, charge, border_radius=max(1, corner - line))
            bolt_box = pygame.Rect(0, 0, int(charge.height * 0.72), charge.height)
            bolt_box.center = charge.center
            bolt = [(0.62, 0.0), (0.12, 0.58), (0.46, 0.58), (0.36, 1.0), (0.88, 0.40), (0.54, 0.40)]
            pygame.draw.polygon(
                surface,
                (255, 255, 255),
                [(bolt_box.left + fx * bolt_box.width, bolt_box.top + fy * bolt_box.height) for fx, fy in bolt],
            )

        def draw_dock(rect, occupied=False):
            radius = scaled(9, rect, 3)
            pygame.draw.rect(surface, colors["dock"], rect, border_radius=radius)
            pygame.draw.rect(surface, colors["dock_line"], rect, width=scaled(2, rect), border_radius=radius)
            center = (rect.centerx, rect.centery - scaled(5, rect))
            draw_battery(center, rect.width * 0.58)
            if rect.width >= 50 and not occupied:
                draw_centered_text("DOCK", pygame.Rect(rect.left, rect.bottom - 20, rect.width, 18), colors["dock_line"])

        def draw_dock_badge(rect):
            # Keeps the charging station recognisable while the robot covers it.
            if rect.width < 40:
                draw_battery((rect.right - 5, rect.top + 5), 10)
                return
            badge = pygame.Rect(rect.left, rect.bottom - 19, rect.width, 20)
            pygame.draw.rect(surface, (255, 255, 255), badge, border_radius=4)
            pygame.draw.rect(surface, colors["dock_line"], badge, width=1, border_radius=4)
            draw_battery((badge.left + 11, badge.centery), 14)
            draw_text("DOCK", (badge.left + 23, badge.top + 1), colors["dock_line"], max_width=badge.width - 26)

        def draw_obstacle(rect):
            pygame.draw.rect(surface, colors["obstacle"], rect, border_radius=scaled(9, rect, 3))
            inset = scaled(16, rect, 4)
            marker = rect.inflate(-2 * inset, -2 * inset)
            pygame.draw.line(surface, colors["panel_line"], marker.topleft, marker.bottomright, scaled(3, rect))
            pygame.draw.line(surface, colors["panel_line"], marker.topright, marker.bottomleft, scaled(3, rect))

        def draw_robot(rect, shadow=True, center_override=None):
            center = center_override or rect.center
            radius = scaled(16, rect, 4)
            if shadow:
                pygame.draw.circle(surface, (145, 158, 178), (center[0] + 2, center[1] + 4), radius + 3)
            pygame.draw.circle(surface, (224, 230, 236), center, radius + scaled(4, rect))
            pygame.draw.circle(surface, colors["robot"], center, radius)
            pygame.draw.circle(surface, colors["robot_dark"], center, radius, width=scaled(3, rect))
            pygame.draw.circle(surface, (242, 246, 250), center, scaled(5, rect, 2))

        def draw_boom(rect, phase=1.0):
            center = rect.center
            scale = 0.92 + 0.22 * np.sin(np.pi * phase)
            rect = rect.inflate(int(rect.width * (scale - 1.0)), int(rect.height * (scale - 1.0)))
            burst = [
                (center[0], rect.top + 1),
                (center[0] + 9, center[1] - 15),
                (rect.right - 3, center[1] - 12),
                (center[0] + 16, center[1]),
                (rect.right - 1, center[1] + 13),
                (center[0] + 7, center[1] + 12),
                (center[0], rect.bottom - 1),
                (center[0] - 8, center[1] + 12),
                (rect.left + 1, center[1] + 13),
                (center[0] - 16, center[1]),
                (rect.left + 3, center[1] - 12),
                (center[0] - 9, center[1] - 15),
            ]
            alpha_ring = max(30, int(150 * (1.0 - phase)))
            pulse = pygame.Surface((rect.width + 34, rect.height + 34), pygame.SRCALPHA)
            pygame.draw.circle(pulse, (239, 68, 68, alpha_ring), (pulse.get_width() // 2, pulse.get_height() // 2), rect.width // 2 + int(16 * phase))
            surface.blit(pulse, (center[0] - pulse.get_width() // 2, center[1] - pulse.get_height() // 2))
            pygame.draw.circle(surface, (248, 113, 113), center, rect.width // 2)
            pygame.draw.polygon(surface, (239, 68, 68), burst)
            pygame.draw.polygon(surface, (255, 214, 10), [p for index, p in enumerate(burst) if index % 2 == 0])
            pygame.draw.circle(surface, (255, 255, 255), center, max(12, rect.width // 5))
            draw_centered_text("BOOM", pygame.Rect(rect.left - 4, center[1] - 10, rect.width + 8, 22), colors["danger"], self._mono_font)

        def draw_collision(rect, phase=1.0):
            center = rect.center
            ring_radius = 12 + int(18 * phase)
            alpha = max(35, int(190 * (1.0 - phase)))
            ring = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
            pygame.draw.circle(ring, (220, 38, 38, alpha), (rect.width // 2, rect.height // 2), ring_radius, width=4)
            surface.blit(ring, rect.topleft)
            jitter = int(4 * np.sin(phase * np.pi * 6))
            spark_color = (255, 214, 10)
            for angle in range(0, 360, 45):
                rad = np.deg2rad(angle)
                inner = (
                    center[0] + int(np.cos(rad) * (8 + jitter)),
                    center[1] + int(np.sin(rad) * (8 + jitter)),
                )
                outer = (
                    center[0] + int(np.cos(rad) * (18 + 10 * phase)),
                    center[1] + int(np.sin(rad) * (18 + 10 * phase)),
                )
                pygame.draw.line(surface, spark_color, inner, outer, width=3)
            badge = pygame.Rect(0, 0, 48, 20)
            badge.center = (center[0], center[1] - 24)
            pygame.draw.rect(surface, (254, 242, 242), badge, border_radius=10)
            pygame.draw.rect(surface, colors["danger"], badge, width=1, border_radius=10)
            draw_centered_text("BUMP", badge, colors["danger"], self._mono_font)

        def draw_legend_marker(rect, kind):
            # Reuse the grid drawers at legend size so each icon matches the board exactly.
            if kind == "dock":
                draw_dock(rect)
            elif kind == "robot":
                draw_dirt(rect, 0)
                draw_robot(rect, shadow=False)
            elif kind == "obstacle":
                draw_obstacle(rect)
            else:
                draw_dirt(rect, {"clean": 0, "dirt_1": 1, "dirt_2": 2, "dirt_3": 3}[kind])
            if kind != "dock":
                pygame.draw.rect(surface, colors["grid"], rect, width=1, border_radius=scaled(10, rect, 3))

        def draw_dirt_tint(rect, end_color, radius):
            """A saturated Magma-inspired cell fill, clipped to rounded corners."""
            gradient = pygame.Surface(rect.size, pygame.SRCALPHA)
            # Preserve enough contrast for the dots while making level differences
            # clear from the full-map view.  The lower edge carries the true level
            # colour, echoed again by the legend swatches.
            start_color = tuple(round(255 - (255 - channel) * 0.42) for channel in end_color)
            for y in range(rect.height):
                amount = y / max(rect.height - 1, 1)
                amount = amount ** 0.85
                color = tuple(round(a + (b - a) * amount) for a, b in zip(start_color, end_color))
                pygame.draw.line(gradient, color, (0, y), (rect.width, y))
            mask = pygame.Surface(rect.size, pygame.SRCALPHA)
            pygame.draw.rect(mask, (255, 255, 255, 255), mask.get_rect(), border_radius=radius)
            gradient.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
            surface.blit(gradient, rect.topleft)

        def draw_dirt(rect, level):
            radius = scaled(10, rect, 3)
            if level == 0:
                pygame.draw.rect(surface, colors["tile"], rect, border_radius=radius)
            else:
                draw_dirt_tint(rect, colors[f"dirt_{level}_bg"], radius)
            if level == 0:
                return

            # Central dot clusters keep the board quiet while making the amount of
            # dirt immediately comparable between cells.  The pattern is fixed so
            # screenshots and recorded videos are reproducible.
            dots = (
                [(-12, -8), (10, -12), (-3, 9)],
                [
                    (-14, -13), (5, -15), (15, -4), (-8, -2), (-16, 10),
                    (7, 13),
                ],
                [
                    (-16, -15), (-3, -17), (11, -13), (-11, -6), (4, -3),
                    (18, 1), (-18, 8), (-5, 10), (9, 12), (1, 19),
                ],
            )[level - 1]
            dot_color = colors[f"dirt_{level}"]
            dot_radius = scaled(3 if level == 1 else 4, rect, 2)
            cx, cy = rect.center
            for dx, dy in dots:
                pygame.draw.circle(
                    surface,
                    dot_color,
                    (cx + offset(dx, rect), cy + offset(dy, rect)),
                    dot_radius,
                )

        def draw_dirt_scale(rect):
            """Continuous heatmap with ticks at the discrete environment levels."""
            stops = [(255, 255, 255), colors["dirt_1"], colors["dirt_2"], colors["dirt_3"]]
            for x in range(rect.width):
                position = x / max(rect.width - 1, 1) * (len(stops) - 1)
                left_index = min(int(position), len(stops) - 2)
                amount = position - left_index
                left, right = stops[left_index], stops[left_index + 1]
                color = tuple(round(a + (b - a) * amount) for a, b in zip(left, right))
                pygame.draw.line(surface, color, (rect.left + x, rect.top), (rect.left + x, rect.bottom - 1))
            pygame.draw.rect(surface, colors["grid"], rect, width=1, border_radius=5)
            for index in range(4):
                x = rect.left + round(index * (rect.width - 1) / 3)
                tick_color = (255, 255, 255) if index >= 2 else colors["muted"]
                pygame.draw.line(surface, tick_color, (x, rect.bottom - 4), (x, rect.bottom + 4), width=2)

        def draw_tile(pos, rect):
            pygame.draw.rect(surface, (214, 223, 235), rect.move(1, 2), border_radius=11)
            base_color = colors["tile_alt"] if (pos[0] + pos[1]) % 2 == 0 else colors["tile"]
            pygame.draw.rect(surface, base_color, rect, border_radius=11)
            inner = rect.inflate(-9, -9)
            if pos == self._previous_robot_pos and pos != state.robot_pos:
                pygame.draw.rect(surface, colors["tile_seen"], inner, border_radius=10)
            if pos == self.dock_pos:
                draw_dock(inner, occupied=pos == state.robot_pos)
            elif pos in set(state.obstacles):
                draw_obstacle(inner)
            else:
                level = int(state.dirt[self.cell_to_idx[pos]])
                draw_dirt(inner, level)
            if (pos[0] - state.robot_pos[0], pos[1] - state.robot_pos[1]) in self.LOCAL_OFFSETS:
                # A light information tint keeps the 3x3 field visible without
                # obscuring the dirt-scale colours underneath it.
                tint = pygame.Surface(inner.size, pygame.SRCALPHA)
                tint.fill((*colors["observation"], 14))
                surface.blit(tint, inner.topleft)
            pygame.draw.rect(surface, colors["grid"], rect, width=1, border_radius=11)
            robot_is_interpolating = (
                self._previous_robot_pos is not None
                and self._previous_robot_pos != state.robot_pos
                and not self._last_manual_reset
                and robot_progress < 0.999
            )
            if pos == state.robot_pos:
                pygame.draw.rect(surface, colors["accent"], rect.inflate(-4, -4), width=3, border_radius=12)
                if not robot_is_interpolating:
                    draw_robot(inner)
                    if pos == self.dock_pos:
                        draw_dock_badge(inner)

        grid_left = margin + axis_gutter
        grid_top = margin + header_height + axis_gutter
        panel_left = grid_left + map_width + margin

        def cell_rect(pos):
            row, col = pos
            return pygame.Rect(
                grid_left + (col - 1) * cell_size,
                grid_top + (row - 1) * cell_size,
                cell_size,
                cell_size,
            )

        def draw_dashed_rect(rect, color, dash=10, gap=6):
            for x in range(rect.left, rect.right, dash + gap):
                for y in (rect.top, rect.bottom):
                    pygame.draw.line(surface, color, (x, y), (min(x + dash, rect.right), y), 2)
            for y in range(rect.top, rect.bottom, dash + gap):
                for x in (rect.left, rect.right):
                    pygame.draw.line(surface, color, (x, y), (x, min(y + dash, rect.bottom)), 2)

        draw_text("CleaningRobots-v0", (margin, 11), colors["text"], self._title_font)
        draw_text("Full map", (margin, 49), colors["muted"], self._small_font)
        dirt_mode = "DYNAMIC DIRT" if np.any(self.rho[:3] > 0) else "STATIC DIRT"
        mode_rect = pygame.Rect(margin + 94, 45, 140, 24)
        draw_pill(mode_rect, dirt_mode, colors["accent_soft"], colors["accent"])
        draw_text(self.render_layout, (margin, 78), colors["muted"])

        grid_bg = pygame.Rect(grid_left - 2, grid_top - 2, grid_width + 4, grid_height + 4)
        draw_shadow(grid_bg, radius=16, alpha=24)
        pygame.draw.rect(surface, colors["board"], grid_bg, border_radius=16)
        pygame.draw.rect(surface, colors["panel_line"], grid_bg, width=1, border_radius=16)
        for col in range(1, self.grid_cols + 1):
            label_rect = pygame.Rect(cell_rect((1, col)).left, grid_top - axis_gutter, cell_size, axis_gutter)
            draw_centered_text(str(col), label_rect, colors["muted"], self._mono_font)
        for row in range(1, self.grid_rows + 1):
            label_rect = pygame.Rect(grid_left - axis_gutter, cell_rect((row, 1)).top, axis_gutter, cell_size)
            draw_centered_text(str(row), label_rect, colors["muted"], self._mono_font)
        for row in range(1, self.grid_rows + 1):
            for col in range(1, self.grid_cols + 1):
                rect = cell_rect((row, col))
                draw_tile((row, col), rect)
                if self._last_boom_pos == (row, col):
                    draw_boom(rect.inflate(-12, -12), boom_phase)

        if self._last_move_case == "bump" and self._last_collision_pos is not None:
            collision_pos = self._last_collision_pos
            if self._is_inside(collision_pos):
                collision_rect = cell_rect(collision_pos).inflate(-10, -10)
            else:
                current_rect = cell_rect(state.robot_pos).inflate(-10, -10)
                collision_rect = current_rect.copy()
                target = collision_pos
                if target[0] < 1:
                    collision_rect.centery = current_rect.top + 4
                elif target[0] > self.grid_rows:
                    collision_rect.centery = current_rect.bottom - 4
                elif target[1] < 1:
                    collision_rect.centerx = current_rect.left + 4
                elif target[1] > self.grid_cols:
                    collision_rect.centerx = current_rect.right - 4
            draw_collision(collision_rect, collision_phase)

        if (
            self._previous_robot_pos is not None
            and self._previous_robot_pos != state.robot_pos
            and not self._last_manual_reset
            and robot_progress < 0.999
        ):
            start_rect = cell_rect(self._previous_robot_pos).inflate(-9, -9)
            end_rect = cell_rect(state.robot_pos).inflate(-9, -9)
            start_center = start_rect.center
            end_center = end_rect.center
            moving_center = (
                int(start_center[0] + (end_center[0] - start_center[0]) * robot_progress),
                int(start_center[1] + (end_center[1] - start_center[1]) * robot_progress),
            )
            pygame.draw.line(surface, colors["accent_soft"], start_center, end_center, width=8)
            pygame.draw.line(surface, colors["accent"], start_center, moving_center, width=3)
            draw_robot(end_rect, center_override=moving_center)

        # The same offsets define the nine local status features, including self.
        row, col = state.robot_pos
        visible = [(row + dr, col + dc) for dr, dc in self.LOCAL_OFFSETS
                   if self._is_inside((row + dr, col + dc))]
        view_rect = cell_rect(visible[0]).copy()
        for pos in visible[1:]:
            view_rect.union_ip(cell_rect(pos))
        draw_dashed_rect(view_rect.inflate(-4, -4), colors["observation"], dash=9, gap=5)
        footer_y = grid_top + grid_height + 22
        draw_dashed_rect(pygame.Rect(grid_left, footer_y, 30, 20), colors["observation"], 6, 4)
        draw_text("Local observation (3 x 3)", (grid_left + 42, footer_y + 1), colors["observation"], self._font)
        draw_text("Robot cell + 8 neighbors", (grid_left + 42, footer_y + 30), colors["muted"])
        draw_text("Outside-grid neighbors: blocked", (grid_left + 42, footer_y + 54), colors["muted"])

        panel = pygame.Rect(panel_left, grid_top, side_panel_width, height - grid_top - margin)
        pygame.draw.rect(surface, colors["panel"], panel, border_radius=6)
        pygame.draw.rect(surface, colors["panel_line"], panel, width=1, border_radius=6)

        total_dirt = int(sum(state.dirt))
        dirty_cells = sum(level > 0 for level in state.dirt)
        shown_battery = state.battery
        shown_step_count = self._step_count
        if self._previous_battery is not None:
            shown_battery = self._previous_battery + (state.battery - self._previous_battery) * ui_progress
        if self._previous_step_count is not None:
            shown_step_count = self._previous_step_count + (self._step_count - self._previous_step_count) * ui_progress
        battery_ratio = shown_battery / max(self.battery_capacity, 1)
        battery_color = colors["battery"] if battery_ratio > 0.25 else colors["danger"]
        reward_color = colors["battery"] if self._last_reward >= 0 else colors["danger"]
        action_label = self.ACTION_LABELS.get(self._last_action_name, "Reset")

        y = panel.top + 18
        draw_section_label("Run Status", y)
        is_bump = self._last_move_case == "bump"
        mode_label = ("RESET" if self._last_manual_reset else "BUMP" if is_bump
                      else "HORIZON" if self._step_count >= self._max_steps
                      else "ACTIVE" if self._last_action_name else "READY")
        mode_fill = (254, 242, 242) if self._last_manual_reset or is_bump else (236, 253, 245)
        mode_color = colors["danger"] if self._last_manual_reset or is_bump else colors["battery"]
        draw_pill(pygame.Rect(panel.right - 100, y - 1, 80, 22), mode_label, mode_fill, mode_color)
        y += 44

        draw_text("Battery", (panel.left + 18, y), colors["muted"])
        draw_text(f"{int(round(shown_battery))}/{self.battery_capacity}", (panel.right - 88, y), battery_color, self._mono_font)
        battery_rect = pygame.Rect(panel.left + 18, y + 23, side_panel_width - 36, 12)
        pygame.draw.rect(surface, (226, 232, 240), battery_rect, border_radius=4)
        fill_rect = battery_rect.copy()
        fill_rect.width = max(0, min(battery_rect.width, int(battery_rect.width * battery_ratio)))
        if fill_rect.width:
            pygame.draw.rect(surface, battery_color, fill_rect, border_radius=4)
        y += 50

        card_width = (side_panel_width - 58) // 2
        action_color = colors["danger"] if is_bump else colors["accent"]
        draw_card(pygame.Rect(panel.left + 18, y, card_width, 56), "Last Action", action_label, action_color)
        draw_card(
            pygame.Rect(panel.left + 40 + card_width, y, card_width, 56),
            "Position (row, col)",
            f"{state.robot_pos[0]}, {state.robot_pos[1]}",
        )
        y += 66
        draw_card(pygame.Rect(panel.left + 18, y, card_width, 56), "Dirty cells", str(dirty_cells), colors["warning"])
        draw_card(pygame.Rect(panel.left + 40 + card_width, y, card_width, 56), "Total dirt level", str(total_dirt), colors["warning"])
        y += 66
        draw_card(pygame.Rect(panel.left + 18, y, card_width, 56), "Last Reward", f"{self._last_reward:.1f}", reward_color)
        draw_card(
            pygame.Rect(panel.left + 40 + card_width, y, card_width, 56),
            "Step",
            f"{int(round(shown_step_count))}/{self._max_steps}",
            colors["text"],
        )
        y += 66

        draw_card(
            pygame.Rect(panel.left + 18, y, side_panel_width - 36, 56),
            "Episode Return",
            f"{self._episode_return:.1f}",
            colors["accent"],
        )
        y += 66
        draw_section_label("Map Key", y)
        y += 42

        legend_items = [
            ("Charging dock", "dock"),
            ("Robot", "robot"),
            ("Obstacle", "obstacle"),
        ]
        legend_col_width = (side_panel_width - 54) // 2
        for index, (label, kind) in enumerate(legend_items):
            col = index % 2
            row = index // 2
            item_x = panel.left + 18 + col * legend_col_width
            item_y = y + row * 46
            icon_rect = pygame.Rect(item_x, item_y - 9, 38, 38)
            draw_legend_marker(icon_rect, kind)
            draw_text(label, (item_x + 44, item_y + 1), colors["text"], max_width=legend_col_width - 48)

        dirt_key_y = y + 96
        key_left = panel.left + 18
        key_width = side_panel_width - 36
        draw_text("Dirt intensity", (key_left, dirt_key_y), colors["text"], self._font)
        draw_text("Darker colour + more dots = higher level", (key_left, dirt_key_y + 23), colors["muted"], max_width=key_width)
        # Inset the heatmap so endpoint labels can be centred on their tick.
        dirt_scale_rect = pygame.Rect(key_left + 32, dirt_key_y + 45, key_width - 64, 28)
        draw_dirt_scale(dirt_scale_rect)
        dirt_labels = [("Clean", ""), ("Dirt level", "1"), ("Dirt level", "2"), ("Dirt level", "3")]
        label_width = 82
        for index, (label, level) in enumerate(dirt_labels):
            label_center = dirt_scale_rect.left + round(index * (dirt_scale_rect.width - 1) / 3)
            label_rect = pygame.Rect(
                label_center - label_width // 2,
                dirt_scale_rect.bottom + 8,
                label_width,
                32,
            )
            if label:
                draw_centered_text(label, pygame.Rect(label_rect.left, label_rect.top, label_rect.width, 16), colors["muted"], self._small_font)
            draw_centered_text(level, pygame.Rect(label_rect.left, label_rect.top + 15, label_rect.width, 17), colors["text"] if label else colors["muted"], self._small_font)

        status_y = panel.bottom - 76
        draw_text("Controller", (panel.left + 18, status_y), colors["muted"])
        draw_text(self.render_source, (panel.left + 18, status_y + 22), colors["text"], self._font, max_width=side_panel_width - 36)
        status = "Low battery" if battery_ratio <= 0.25 else "At charging dock" if state.robot_pos == self.dock_pos else "Away from dock"
        draw_text(status, (panel.left + 18, status_y + 46), battery_color)

        if show_home:
            ticks = pygame.time.get_ticks()
            overlay = pygame.Surface((width, height), pygame.SRCALPHA)
            overlay.fill((15, 23, 42, 172))
            surface.blit(overlay, (0, 0))
            home = pygame.Rect(0, 0, 530, 300)
            home.center = (width // 2, height // 2)
            draw_shadow(home, radius=24, alpha=45)
            pygame.draw.rect(surface, (248, 250, 252), home, border_radius=22)
            pygame.draw.rect(surface, colors["panel_line"], home, width=1, border_radius=22)

            logo_center = (home.left + 96, home.top + 92)
            pulse = 1.0 + 0.08 * np.sin(ticks / 180.0)
            logo_rect = pygame.Rect(0, 0, int(88 * pulse), int(88 * pulse))
            logo_rect.center = logo_center
            pygame.draw.circle(surface, (219, 234, 254), logo_center, logo_rect.width // 2)
            pygame.draw.circle(surface, colors["robot"], logo_center, max(24, logo_rect.width // 3))
            pygame.draw.circle(surface, (255, 255, 255), logo_center, max(8, logo_rect.width // 9))
            pygame.draw.circle(surface, colors["robot_dark"], logo_center, max(24, logo_rect.width // 3), width=4)
            for angle in range(0, 360, 45):
                rad = np.deg2rad(angle + ticks / 20.0)
                dot = (
                    int(logo_center[0] + np.cos(rad) * 62),
                    int(logo_center[1] + np.sin(rad) * 62),
                )
                pygame.draw.circle(surface, colors["accent"], dot, 3)

            draw_text("Vacuum Cleaner Simulation", (home.left + 170, home.top + 62), colors["text"], self._title_font)
            draw_text("Loading policy rollout...", (home.left + 172, home.top + 96), colors["muted"], self._font)
            draw_pill(pygame.Rect(home.left + 172, home.top + 130, 118, 26), dirt_mode, colors["accent_soft"], colors["accent"])

            bar = pygame.Rect(home.left + 170, home.top + 182, 300, 16)
            pygame.draw.rect(surface, (226, 232, 240), bar, border_radius=8)
            wave = 0.5 + 0.5 * np.sin(ticks / 260.0)
            fill = bar.copy()
            fill.width = max(18, int(bar.width * (0.35 + 0.55 * wave)))
            pygame.draw.rect(surface, colors["accent"], fill, border_radius=8)

            for i in range(18):
                px = home.left + 48 + ((i * 43 + ticks // 14) % (home.width - 96))
                py = home.bottom - 48 - int(18 * np.sin((ticks / 210.0) + i))
                pygame.draw.circle(surface, (148, 163, 184), (px, py), 2 + (i % 3))

        return np.transpose(pygame.surfarray.array3d(surface), axes=(1, 0, 2))

    def render(self):
        if self.render_mode is None:
            return None
        if self.render_mode == "ansi":
            return self._render_ansi()

        if self.render_mode == "human":
            pygame = self._load_pygame()
            show_home = self._step_count == 0 and self._last_action_name is None
            final_frame = self._render_frame(
                robot_progress=1.0,
                ui_progress=1.0,
                boom_phase=1.0,
                collision_phase=1.0,
                show_home=show_home,
            )
            if self._window is None:
                frame_width, frame_height = final_frame.shape[1], final_frame.shape[0]
                pygame.display.init()
                desktop_width, desktop_height = pygame.display.get_desktop_sizes()[0]
                # Shrink to fit the screen, leaving room for the title bar and taskbar.
                scale = min(1.0, (desktop_width - 40) / frame_width, (desktop_height - 110) / frame_height)
                self._window_size = (int(frame_width * scale), int(frame_height * scale))
                os.environ.setdefault(
                    "SDL_VIDEO_WINDOW_POS", f"{max(0, (desktop_width - self._window_size[0]) // 2)},40"
                )
                self._window = pygame.display.set_mode(self._window_size)
                pygame.display.set_caption("CleaningRobots")
            if self._clock is None:
                self._clock = pygame.time.Clock()

            animate_move = (
                self._previous_robot_pos is not None
                and self._current_state is not None
                and self._previous_robot_pos != self._current_state.robot_pos
                and not self._last_manual_reset
            )
            animate_ui = self._previous_battery is not None or self._previous_step_count is not None
            if show_home:
                progress_values = tuple(i / 36 for i in range(1, 37))
            elif self._last_manual_reset:
                progress_values = tuple(i / 18 for i in range(1, 19))
            elif self._last_move_case == "bump":
                progress_values = tuple(i / 14 for i in range(1, 15))
            elif animate_move or animate_ui:
                progress_values = (0.18, 0.36, 0.58, 0.78, 1.0)
            else:
                progress_values = (1.0,)
            for progress in progress_values:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self.close()
                        return None
                if show_home:
                    frame = self._render_frame(
                        robot_progress=1.0,
                        ui_progress=1.0,
                        boom_phase=1.0,
                        collision_phase=1.0,
                        show_home=True,
                    )
                elif progress >= 0.999:
                    frame = final_frame
                else:
                    frame = self._render_frame(
                        robot_progress=progress,
                        ui_progress=progress,
                        boom_phase=progress,
                        collision_phase=progress,
                        show_home=False,
                    )
                surface = pygame.surfarray.make_surface(np.transpose(frame, axes=(1, 0, 2)))
                if surface.get_size() != self._window_size:
                    surface = pygame.transform.smoothscale(surface, self._window_size)
                self._window.blit(surface, (0, 0))
                pygame.display.flip()
                self._clock.tick(30 if show_home or self._last_manual_reset or self._last_move_case == "bump" else max(24, self.metadata["render_fps"]))
            return None
        if self.render_mode == "rgb_array":
            return self._render_frame()
        return None

    def close(self) -> None:
        if self._pygame is not None:
            if self._window is not None:
                self._pygame.display.quit()
            self._pygame.quit()
        self._window = None
        self._window_size = None
        self._clock = None
        self._font = None
        self._small_font = None
        self._title_font = None
        self._mono_font = None
        self._pygame = None


VacuumCleaningEnv = CleaningRobotEnv

ensure_env_registered()
