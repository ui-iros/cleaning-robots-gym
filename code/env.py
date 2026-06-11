from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import yaml
from gymnasium import spaces
from gymnasium.envs.registration import register, registry

Coord = Tuple[int, int]
ConfigDict = Dict[str, Any]

CONFIG_DIR = Path(__file__).resolve().parent / "config"
ENV_CONFIG_MAP = {
    "VacuumCleaner-v1": "config_1.yaml",
    "VacuumCleaner-v2": "config_2.yaml",
}


@dataclass(frozen=True)
class State:
    robot_pos: Coord
    battery: int
    dirt: Tuple[int, ...]
    obstacles: Tuple[Coord, ...]
    is_failure: bool = False


def _load_yaml_file(path: Path) -> ConfigDict:
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a mapping: {path}")
    return data


def _deep_merge(base: ConfigDict, override: Optional[ConfigDict]) -> ConfigDict:
    merged = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_env_config(config_name: Optional[str] = None, config_path: Optional[str | Path] = None) -> ConfigDict:
    if config_path is not None:
        path = Path(config_path)
    else:
        selected_name = config_name or "config_1.yaml"
        path = Path(selected_name)
        if not path.is_absolute():
            path = CONFIG_DIR / path
    if not path.exists():
        raise FileNotFoundError(f"Environment config not found: {path}")
    return _load_yaml_file(path)


def register_env_variant(env_id: str, config_name: str) -> None:
    if env_id in registry:
        return
    register(
        id=env_id,
        entry_point="env:VacuumCleaningEnv",
        kwargs={"config_name": config_name},
        order_enforce=False,
        disable_env_checker=True,
    )


def ensure_env_registered() -> None:
    for env_id, config_name in ENV_CONFIG_MAP.items():
        register_env_variant(env_id, config_name)


class VacuumCleaningEnv(gym.Env):
    metadata = {"render_modes": []}

    ACTIONS = ["N", "S", "E", "W", "Stay", "Clean", "Charge"]
    MOVE_ACTIONS = {"N", "S", "E", "W"}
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

        yaml_config = load_env_config(config_name=config_name, config_path=config_path)
        self.config = _deep_merge(yaml_config, config)

        self.grid_rows = int(self.config["grid_rows"])
        self.grid_cols = int(self.config["grid_cols"])
        self.battery_capacity = int(self.config.get("battery_capacity", 100))
        self.charge_amount = int(self.config.get("charge_amount", 5))
        self._max_steps = int(self.config.get("max_steps", 500))
        self.random_seed = int(self.config.get("random_seed", 12345))

        self.cells: List[Coord] = [
            (x, y) for x in range(1, self.grid_rows + 1) for y in range(1, self.grid_cols + 1)
        ]
        self.cell_to_idx: Dict[Coord, int] = {cell: idx for idx, cell in enumerate(self.cells)}

        dock_cfg = self.config.get("dock_position", [1, 1])
        self.dock_pos = tuple(dock_cfg)
        if self.dock_pos not in self.cells:
            raise ValueError(f"dock_position {self.dock_pos} is outside the grid.")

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

        reward_cfg = self.config.get("rewards", {})
        self.step_cost = float(reward_cfg.get("step_cost", 1.0))
        self.move_cost = float(reward_cfg.get("move_cost", 1.0))
        self.slip_penalty = float(reward_cfg.get("slip_penalty", 2.0))
        self.bump_penalty = float(reward_cfg.get("bump_penalty", 5.0))
        self.idle_penalty = float(reward_cfg.get("idle_penalty", 2.0))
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
        self.return_weight = float(reward_cfg.get("lambda_return", 2.0))
        self.low_battery_threshold = int(reward_cfg.get("low_battery_threshold", 25))
        self.reset_penalty = float(reward_cfg.get("reset_penalty", 100.0))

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

    def _build_possible_obstacle_sets(self, obstacle_cfg: ConfigDict) -> List[Tuple[Coord, ...]]:
        mode = obstacle_cfg.get("mode", "sampled")
        count = int(obstacle_cfg.get("count", 1))
        if mode == "fixed":
            if "positions" in obstacle_cfg:
                layouts = [tuple(tuple(pos) for pos in obstacle_cfg["positions"])]
            else:
                layouts = [(tuple(obstacle_cfg.get("position", [self.grid_rows, self.grid_cols])),)]
        elif mode == "sampled":
            if "layouts" in obstacle_cfg:
                layouts = [tuple(tuple(pos) for pos in layout) for layout in obstacle_cfg["layouts"]]
            elif "positions" in obstacle_cfg and count == 1:
                layouts = [(tuple(pos),) for pos in obstacle_cfg["positions"]]
            else:
                candidates = [cell for cell in self.cells if cell != self.dock_pos]
                layouts = []
                if count == 1:
                    layouts = [(cell,) for cell in candidates]
                else:
                    import itertools

                    layouts = [tuple(combo) for combo in itertools.combinations(candidates, count)]
        else:
            raise ValueError(f"Unsupported obstacle mode: {mode}")

        valid_layouts: List[Tuple[Coord, ...]] = []
        for layout in layouts:
            unique = tuple(sorted(set(tuple(pos) for pos in layout)))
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
        low = [0, 0, 0] + [0] * 5 + [-3, -3]
        high = [self.grid_rows, self.grid_cols, self.battery_capacity] + [5] * 5 + [3, 3]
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
        battery: int,
        dirt: Tuple[int, ...],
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
            battery=int(np.clip(battery, 0, self.battery_capacity)),
            dirt=tuple(int(level) for level in dirt_list),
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
        rd_x, rd_y = self._scaled_relative_dock_distance(state.robot_pos)
        return np.array([x, y, state.battery, *z, rd_x, rd_y], dtype=np.float32)

    def _adjacent_status_vector(self, state: State) -> List[int]:
        x, y = state.robot_pos
        positions = [
            (x, y),
            (x - 1, y),
            (x, y + 1),
            (x + 1, y),
            (x, y - 1),
        ]
        return [self._cell_status(pos, state) for pos in positions]

    def _cell_status(self, pos: Coord, state: State) -> int:
        if not self._is_inside(pos) or pos in set(state.obstacles):
            return self.STATUS_BLOCKED
        if pos == self.dock_pos:
            return self.STATUS_DOCK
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

        obstacles = self.possible_obstacle_sets[int(self.np_random.integers(0, len(self.possible_obstacle_sets)))]
        self._set_episode_obstacles(obstacles)

        battery = int(self.np_random.integers(0, self.battery_capacity + 1))
        dirt = [0] * len(self.cells)
        for cell in self.variable_cells:
            dirt[self.cell_to_idx[cell]] = int(self.np_random.choice([0, 1, 2, 3], p=self.initial_dirt_probs))

        self._current_state = self._make_state(self.dock_pos, battery, tuple(dirt), self.obstacles)
        self._step_count = 0
        return self._state_to_obs(self._current_state), {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        if self._current_state is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        if not isinstance(action, (int, np.integer)):
            raise TypeError(f"Action must be int, got {type(action)}")
        if action < 0 or action >= len(self.ACTIONS):
            raise ValueError(f"Invalid action {action}. Must be in [0, {len(self.ACTIONS) - 1}]")

        action_name = self.ACTIONS[int(action)]
        next_state, reward, manual_reset = self._step_mpi(self._current_state, action_name)
        self._current_state = next_state
        if not next_state.is_failure:
            self._set_episode_obstacles(next_state.obstacles)
        self._step_count += 1

        terminated = next_state.is_failure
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
        }
        return self._state_to_obs(next_state), reward, terminated, truncated, info

    def _step_mpi(self, state: State, action: str) -> Tuple[State, float, bool]:
        if state.is_failure:
            return self._failure_state(), 0.0, False

        battery_after = self._next_battery(state, action)
        clean_dirt = self._apply_cleaning(state.dirt, state.robot_pos, action, state.obstacles)
        dirt_next = self._sample_dirt_spontaneous_evolution(clean_dirt, state.obstacles)

        movement_outcomes = self._movement_outcomes(state.robot_pos, action, state.obstacles)
        move_probs = np.array([prob for prob, _, _ in movement_outcomes], dtype=float)
        move_probs /= move_probs.sum()
        move_idx = int(self.np_random.choice(len(movement_outcomes), p=move_probs))
        _, next_pos, move_case = movement_outcomes[move_idx]

        manual_reset = (battery_after == 0) and (next_pos != self.dock_pos)
        final_pos = self.dock_pos if manual_reset else next_pos
        next_state = self._make_state(final_pos, battery_after, dirt_next, state.obstacles)
        reward = self._reward(
            state=state,
            action=action,
            next_state=next_state,
            move_case=move_case,
            old_distance=self._dock_distance_score(state.robot_pos),
            manual_reset=manual_reset,
        )
        return next_state, float(reward), bool(manual_reset)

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
                )
                outcomes.append((move_prob * dirt_prob, next_state, reward))

        total_prob = sum(prob for prob, _, _ in outcomes)
        result = [(prob / total_prob, next_state, reward) for prob, next_state, reward in outcomes]
        self._transition_cache[cache_key] = result
        return result

    def _next_battery(self, state: State, action: str) -> int:
        if action == "Charge":
            if state.robot_pos == self.dock_pos:
                return min(state.battery + self.charge_amount, self.battery_capacity)
            return state.battery
        if action == "Clean":
            return max(state.battery - 2, 0)
        return max(state.battery - 1, 0)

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

    def _apply_cleaning(
        self,
        dirt: Tuple[int, ...],
        robot_pos: Coord,
        action: str,
        obstacles: Tuple[Coord, ...],
    ) -> Tuple[int, ...]:
        if action != "Clean" or robot_pos == self.dock_pos or robot_pos in set(obstacles):
            return dirt
        idx = self.cell_to_idx[robot_pos]
        out = list(dirt)
        out[idx] = max(int(out[idx]) - 1, 0)
        return tuple(out)

    def _dirt_spontaneous_evolution(self, dirt: Tuple[int, ...], obstacles: Tuple[Coord, ...]) -> Dict[Tuple[int, ...], float]:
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
        dirt: Tuple[int, ...],
        obstacles: Tuple[Coord, ...],
    ) -> Tuple[int, ...]:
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
    ) -> float:
        reward = -self.step_cost

        if action in self.MOVE_ACTIONS:
            reward -= self.move_cost
            if move_case == "slip":
                reward -= self.slip_penalty
            elif move_case == "bump":
                reward -= self.bump_penalty
        elif action == "Stay":
            reward -= self.idle_penalty
        elif action == "Clean":
            current_status = self._cell_status(state.robot_pos, state)
            if current_status == self.STATUS_DOCK:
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
            reward -= self.reset_penalty
        elif state.battery <= self.low_battery_threshold:
            reward += self.return_weight * (old_distance - self._dock_distance_score(next_state.robot_pos))

        return float(reward)

    def _dock_distance_score(self, pos: Coord) -> int:
        rd_x, rd_y = self._scaled_relative_dock_distance(pos)
        return abs(rd_x) + abs(rd_y)

    def close(self) -> None:
        pass

    def render(self) -> None:
        pass


ensure_env_registered()
