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
    obstacle_pos: Coord
    is_failure: bool = False
    lock_action: str = ""
    lock_remaining: int = 0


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

    ACTIONS = ["N", "S", "E", "W", "Stay", "Wipe", "Mop", "DeepClean", "Charge"]
    CLEANING_ACTIONS = {"Wipe", "Mop", "DeepClean"}
    ACTION_DURATIONS = {
        "N": 1,
        "S": 1,
        "E": 1,
        "W": 1,
        "Stay": 1,
        "Wipe": 2,
        "Mop": 2,
        "DeepClean": 3,
        "Charge": 1,
    }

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
        self.battery_capacity = int(self.config.get("battery_capacity", 10))
        self.charge_amount = int(self.config.get("charge_amount", 3))
        self._max_steps = int(self.config.get("max_steps", 200))
        self.random_seed = int(self.config.get("random_seed", 12345))

        self.cells: List[Coord] = [
            (x, y) for x in range(1, self.grid_rows + 1) for y in range(1, self.grid_cols + 1)
        ]
        self.cell_to_idx: Dict[Coord, int] = {cell: idx for idx, cell in enumerate(self.cells)}

        dock_cfg = self.config.get("dock_position", [1, 1])
        self.dock_pos = tuple(dock_cfg)
        if self.dock_pos not in self.cells:
            raise ValueError(f"dock_position {self.dock_pos} is outside the grid.")

        obstacle_cfg = self.config.get("obstacle", {})
        self.obstacle_mode = obstacle_cfg.get("mode", "sampled")
        self.include_obstacle_in_observation = bool(
            obstacle_cfg.get("include_in_observation", self.obstacle_mode != "fixed")
        )
        self.possible_obstacle_positions = self._build_possible_obstacle_positions(obstacle_cfg)
        self.obstacle_pos = self.possible_obstacle_positions[0]
        self._set_episode_obstacle(self.obstacle_pos)

        self.p_move = float(self.config.get("p_move", 0.9))
        self.epsilon = float(self.config.get("epsilon", 0.20))
        self.eta_13 = float(self.config.get("eta_13", 0.25))
        self.eta_23 = float(self.config.get("eta_23", 0.50))

        reward_cfg = self.config.get("rewards", {})
        self.step_cost = float(reward_cfg.get("step_cost", 1.0))
        self.dirt_penalty_scale = float(reward_cfg.get("dirt_penalty_scale", 0.5))
        self.depletion_penalty = float(reward_cfg.get("depletion_penalty", 500.0))

        q_cfg = self.config.get("initial_dirt_probs", {"q0": 0.4, "q1": 0.3, "q2": 0.2, "q3": 0.1})
        q = np.array([q_cfg.get(f"q{i}", 0.0) for i in range(4)], dtype=float)
        q_sum = float(np.sum(q))
        self.initial_dirt_probs = (q / q_sum) if q_sum > 0 else np.array([0.25, 0.25, 0.25, 0.25])

        self.observation_space = self._build_observation_space()
        self.action_space = spaces.Discrete(len(self.ACTIONS))

        self._current_state: Optional[State] = None
        self._step_count = 0
        self._transition_cache: Dict[Tuple[State, str], List[Tuple[float, State, float]]] = {}

    def _build_possible_obstacle_positions(self, obstacle_cfg: ConfigDict) -> List[Coord]:
        if self.obstacle_mode == "fixed":
            obstacle_pos = tuple(obstacle_cfg.get("position", [self.grid_rows, self.grid_cols]))
            positions = [obstacle_pos]
        elif self.obstacle_mode == "sampled":
            positions_cfg = obstacle_cfg.get("positions")
            if positions_cfg:
                positions = [tuple(position) for position in positions_cfg]
            else:
                positions = [cell for cell in self.cells if cell != self.dock_pos]
        else:
            raise ValueError(f"Unsupported obstacle mode: {self.obstacle_mode}")

        valid_positions: List[Coord] = []
        for position in positions:
            if position == self.dock_pos:
                raise ValueError("Obstacle cannot overlap with dock.")
            if position not in self.cells:
                raise ValueError(f"Obstacle position {position} is outside the grid.")
            valid_positions.append(position)
        if not valid_positions:
            raise ValueError("At least one obstacle position must be provided.")
        return valid_positions

    def _build_observation_space(self) -> spaces.Box:
        low = [0, 0, 0, 0] + [0] * len(self.cells) + [0, 0]
        high = [
            self.grid_rows,
            self.grid_cols,
            self.battery_capacity,
            1,
        ] + [3] * len(self.cells) + [3, max(self.ACTION_DURATIONS.values()) - 1]

        if self.include_obstacle_in_observation:
            low += [0, 0]
            high += [self.grid_rows, self.grid_cols]

        return spaces.Box(
            low=np.array(low, dtype=np.float32),
            high=np.array(high, dtype=np.float32),
            dtype=np.float32,
        )

    def _variable_cells_for_obstacle(self, obstacle_pos: Coord) -> List[Coord]:
        return [cell for cell in self.cells if cell not in {self.dock_pos, obstacle_pos}]

    def _traversable_cells_for_obstacle(self, obstacle_pos: Coord) -> List[Coord]:
        return [cell for cell in self.cells if cell != obstacle_pos]

    def _set_episode_obstacle(self, obstacle_pos: Coord) -> None:
        self.obstacle_pos = obstacle_pos
        self.obstacle_set = {obstacle_pos}
        self.traversable_cells = self._traversable_cells_for_obstacle(obstacle_pos)
        self.variable_cells = self._variable_cells_for_obstacle(obstacle_pos)

    def _make_state(
        self,
        robot_pos: Coord,
        battery: int,
        dirt: Tuple[int, ...],
        obstacle_pos: Optional[Coord] = None,
        is_failure: bool = False,
        lock_action: str = "",
        lock_remaining: int = 0,
    ) -> State:
        if is_failure:
            return self._failure_state()
        if obstacle_pos is None:
            obstacle_pos = self.obstacle_pos
        if obstacle_pos == self.dock_pos:
            raise ValueError("Obstacle cannot overlap with dock.")
        if obstacle_pos not in self.cells:
            raise ValueError(f"Obstacle {obstacle_pos} is outside the grid.")
        if robot_pos == obstacle_pos:
            raise ValueError("Robot cannot overlap with obstacle.")
        if robot_pos not in self.cells:
            raise ValueError(f"Robot position {robot_pos} is outside the grid.")
        if len(dirt) != len(self.cells):
            raise ValueError("Dirt tuple length must match number of grid cells.")

        dirt_list = list(dirt)
        dirt_list[self.cell_to_idx[self.dock_pos]] = 0
        dirt_list[self.cell_to_idx[obstacle_pos]] = 0

        if lock_remaining <= 0:
            lock_action = ""
            lock_remaining = 0

        return State(
            robot_pos=robot_pos,
            battery=battery,
            dirt=tuple(dirt_list),
            obstacle_pos=obstacle_pos,
            is_failure=False,
            lock_action=lock_action,
            lock_remaining=lock_remaining,
        )

    @staticmethod
    def _failure_state() -> State:
        return State((0, 0), 0, tuple(), (0, 0), True)

    def _is_inside(self, coord: Coord) -> bool:
        x, y = coord
        return 1 <= x <= self.grid_rows and 1 <= y <= self.grid_cols

    def enumerate_all_states(self) -> List[State]:
        all_states: List[State] = []

        for obstacle_pos in self.possible_obstacle_positions:
            traversable_cells = self._traversable_cells_for_obstacle(obstacle_pos)
            variable_cells = self._variable_cells_for_obstacle(obstacle_pos)

            for robot_pos in traversable_cells:
                for battery in range(self.battery_capacity + 1):
                    for dirt_levels in np.ndindex(*(4 for _ in variable_cells)):
                        dirt = [0] * len(self.cells)
                        for cell, level in zip(variable_cells, dirt_levels):
                            dirt[self.cell_to_idx[cell]] = int(level)

                        base_state = self._make_state(robot_pos, battery, tuple(dirt), obstacle_pos)
                        all_states.append(base_state)

                        for action in sorted(self.CLEANING_ACTIONS):
                            for remaining in range(1, self.ACTION_DURATIONS[action]):
                                all_states.append(
                                    self._make_state(
                                        robot_pos,
                                        battery,
                                        tuple(dirt),
                                        obstacle_pos,
                                        lock_action=action,
                                        lock_remaining=remaining,
                                    )
                                )

        all_states.append(self._failure_state())
        return all_states

    def _state_to_obs(self, state: State) -> np.ndarray:
        if state.is_failure:
            obs = [0, 0, 0, 1] + [0] * len(self.cells) + [0, 0]
            if self.include_obstacle_in_observation:
                obs += [0, 0]
            return np.array(obs, dtype=np.float32)

        x, y = state.robot_pos
        obs = [x, y, state.battery, 0] + list(state.dirt) + [
            self._lock_action_code(state.lock_action),
            state.lock_remaining,
        ]
        if self.include_obstacle_in_observation:
            ox, oy = state.obstacle_pos
            obs += [ox, oy]
        return np.array(obs, dtype=np.float32)

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        if seed is not None:
            super().reset(seed=seed)
        elif getattr(self, "np_random", None) is None:
            super().reset(seed=self.random_seed)

        obstacle_pos = self.possible_obstacle_positions[
            int(self.np_random.integers(0, len(self.possible_obstacle_positions)))
        ]
        self._set_episode_obstacle(obstacle_pos)

        battery = int(self.np_random.integers(0, self.battery_capacity + 1))
        dirt = [0] * len(self.cells)
        for cell in self._variable_cells_for_obstacle(obstacle_pos):
            idx = self.cell_to_idx[cell]
            dirt[idx] = int(self.np_random.choice([0, 1, 2, 3], p=self.initial_dirt_probs))

        self._current_state = self._make_state(self.dock_pos, battery, tuple(dirt), obstacle_pos)
        self._step_count = 0
        return self._state_to_obs(self._current_state), {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        if self._current_state is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        if not isinstance(action, (int, np.integer)):
            raise TypeError(f"Action must be int, got {type(action)}")
        if action < 0 or action >= len(self.ACTIONS):
            raise ValueError(f"Invalid action {action}. Must be in [0, {len(self.ACTIONS) - 1}]")

        action_name = self.ACTIONS[action]
        actual_action_name = (
            self._current_state.lock_action if self._current_state.lock_remaining > 0 else action_name
        )

        next_state, reward = self._step_mpi(self._current_state, action_name)

        self._current_state = next_state
        if not next_state.is_failure:
            self._set_episode_obstacle(next_state.obstacle_pos)
        self._step_count += 1

        terminated = next_state.is_failure
        truncated = self._step_count >= self._max_steps
        info = {
            "requested_action": action_name,
            "action": actual_action_name,
            "state": next_state,
            "battery": next_state.battery,
            "total_dirt": sum(next_state.dirt) if not next_state.is_failure else 0,
            "at_dock": next_state.robot_pos == self.dock_pos if not next_state.is_failure else False,
            "locked": next_state.lock_remaining > 0,
            "lock_action": next_state.lock_action,
            "lock_remaining": next_state.lock_remaining,
            "obstacle_pos": next_state.obstacle_pos if not next_state.is_failure else None,
        }
        return self._state_to_obs(next_state), reward, terminated, truncated, info

    def _step_mpi(self, state: State, action: str) -> Tuple[State, float]:
        dist = self._get_transition_distribution(state, action)
        probs = np.array([prob for prob, _, _ in dist], dtype=float)
        probs /= probs.sum()
        idx = int(self.np_random.choice(len(dist), p=probs))
        _, next_state, reward = dist[idx]
        return next_state, float(reward)

    def _get_transition_distribution(self, state: State, action: str) -> List[Tuple[float, State, float]]:
        if state.is_failure:
            return [(1.0, self._failure_state(), 0.0)]

        cache_key = (state, action)
        if cache_key in self._transition_cache:
            return self._transition_cache[cache_key]

        if state.lock_remaining > 0:
            result = self._locked_cleaning_distribution(state)
            self._transition_cache[cache_key] = result
            return result

        if action in self.CLEANING_ACTIONS:
            result = self._start_cleaning_distribution(state, action)
            self._transition_cache[cache_key] = result
            return result

        at_dock = state.robot_pos == self.dock_pos
        next_battery = (
            min(state.battery + self.charge_amount, self.battery_capacity)
            if action == "Charge" and at_dock
            else state.battery if action == "Charge"
            else max(state.battery - 1, 0)
        )

        dirt_dist = self._dirt_spontaneous_evolution(
            state.dirt,
            1,
            obstacle_pos=state.obstacle_pos,
        )

        outcomes: List[Tuple[float, State, float]] = []
        for move_prob, next_pos, move_case in self._movement_outcomes(state.robot_pos, action, state.obstacle_pos):
            if move_prob <= 0:
                continue

            r_case = self._case_reward(action, move_case, state)
            for dirt_next, dirt_prob in dirt_dist.items():
                is_failure = (next_battery == 0) and (next_pos != self.dock_pos)
                next_state = (
                    self._failure_state()
                    if is_failure
                    else self._make_state(next_pos, next_battery, dirt_next, state.obstacle_pos)
                )
                total_dirt = 0 if is_failure else sum(dirt_next)
                reward = (
                    r_case
                    - self.step_cost
                    - self.dirt_penalty_scale * total_dirt
                    - self.depletion_penalty * float(is_failure)
                )
                outcomes.append((move_prob * dirt_prob, next_state, reward))

        total_prob = sum(prob for prob, _, _ in outcomes)
        result = [(1.0, state, -self.step_cost)] if total_prob <= 0 else [
            (prob / total_prob, next_state, reward) for prob, next_state, reward in outcomes
        ]
        self._transition_cache[cache_key] = result
        return result

    def _start_cleaning_distribution(self, state: State, action: str) -> List[Tuple[float, State, float]]:
        return self._cleaning_tick_distribution(
            state=state,
            action=action,
            remaining_before=self.ACTION_DURATIONS[action],
        )

    def _locked_cleaning_distribution(self, state: State) -> List[Tuple[float, State, float]]:
        return self._cleaning_tick_distribution(
            state=state,
            action=state.lock_action,
            remaining_before=state.lock_remaining,
        )

    def _cleaning_tick_distribution(
        self,
        state: State,
        action: str,
        remaining_before: int,
    ) -> List[Tuple[float, State, float]]:
        final_tick = remaining_before == 1
        next_battery = max(state.battery - 1, 0)
        dirt_before_evolution = (
            self._apply_cleaning(state.dirt, state.robot_pos, action) if final_tick else state.dirt
        )
        dirt_dist = self._dirt_spontaneous_evolution(
            dirt_before_evolution,
            1,
            excluded_cells={state.robot_pos},
            obstacle_pos=state.obstacle_pos,
        )
        r_case = self._case_reward(action, "none", state) if final_tick else 0.0

        outcomes: List[Tuple[float, State, float]] = []
        for dirt_next, dirt_prob in dirt_dist.items():
            is_failure = (next_battery == 0) and (state.robot_pos != self.dock_pos)
            if is_failure:
                next_state = self._failure_state()
            elif final_tick:
                next_state = self._make_state(state.robot_pos, next_battery, dirt_next, state.obstacle_pos)
            else:
                next_state = self._make_state(
                    state.robot_pos,
                    next_battery,
                    dirt_next,
                    state.obstacle_pos,
                    lock_action=action,
                    lock_remaining=remaining_before - 1,
                )

            total_dirt = 0 if is_failure else sum(dirt_next)
            reward = (
                r_case
                - self.step_cost
                - self.dirt_penalty_scale * total_dirt
                - self.depletion_penalty * float(is_failure)
            )
            outcomes.append((dirt_prob, next_state, reward))

        total_prob = sum(prob for prob, _, _ in outcomes)
        if total_prob <= 0:
            return [(1.0, state, -self.step_cost)]
        return [(prob / total_prob, next_state, reward) for prob, next_state, reward in outcomes]

    def _movement_outcomes(
        self,
        pos: Coord,
        action: str,
        obstacle_pos: Coord,
    ) -> List[Tuple[float, Coord, str]]:
        if action not in {"N", "S", "E", "W"}:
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

        if not self._is_inside(target) or target == obstacle_pos:
            return [(1.0, pos, "bump")]

        return [
            (self.p_move, target, "success"),
            (1.0 - self.p_move, pos, "slip"),
        ]

    def _apply_cleaning(self, dirt: Tuple[int, ...], robot_pos: Coord, action: str) -> Tuple[int, ...]:
        if action not in self.CLEANING_ACTIONS:
            return dirt

        idx = self.cell_to_idx[robot_pos]
        current = int(dirt[idx])
        out = list(dirt)

        if action == "Wipe":
            if current == 1:
                out[idx] = 0
            elif current == 3:
                out[idx] = 2
        elif action == "Mop":
            if current == 2:
                out[idx] = 0
            elif current == 3:
                out[idx] = 1
        elif action == "DeepClean" and current in {1, 2, 3}:
            out[idx] = 0

        return tuple(out)

    def _dirt_spontaneous_evolution(
        self,
        dirt: Tuple[int, ...],
        steps: int,
        excluded_cells: Optional[set] = None,
        obstacle_pos: Optional[Coord] = None,
    ) -> Dict[Tuple[int, ...], float]:
        if obstacle_pos is None:
            obstacle_pos = self.obstacle_pos

        dist: Dict[Tuple[int, ...], float] = {dirt: 1.0}
        for _ in range(steps):
            next_dist: Dict[Tuple[int, ...], float] = {}
            for current_dirt, prob in dist.items():
                step_dist = self._dirt_one_step_distribution(
                    current_dirt,
                    excluded_cells,
                    obstacle_pos=obstacle_pos,
                )
                for next_dirt, step_prob in step_dist.items():
                    next_dist[next_dirt] = next_dist.get(next_dirt, 0.0) + prob * step_prob
            dist = next_dist
        return dist

    def _dirt_one_step_distribution(
        self,
        dirt: Tuple[int, ...],
        excluded_cells: Optional[set] = None,
        obstacle_pos: Optional[Coord] = None,
    ) -> Dict[Tuple[int, ...], float]:
        if obstacle_pos is None:
            obstacle_pos = self.obstacle_pos

        excluded_cells = excluded_cells or set()
        dist: Dict[Tuple[int, ...], float] = {dirt: 1.0}

        for cell in self._variable_cells_for_obstacle(obstacle_pos):
            if cell in excluded_cells:
                continue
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
            mod[self.cell_to_idx[obstacle_pos]] = 0
            mod_t = tuple(mod)
            final[mod_t] = final.get(mod_t, 0.0) + prob
        return final

    def _tile_transition_probs(self, level: int) -> Dict[int, float]:
        if level == 0:
            return {
                0: 1.0 - self.epsilon,
                1: 0.55 * self.epsilon,
                2: 0.30 * self.epsilon,
                3: 0.15 * self.epsilon,
            }
        if level == 1:
            return {1: 1.0 - self.eta_13, 3: self.eta_13}
        if level == 2:
            return {2: 1.0 - self.eta_23, 3: self.eta_23}
        return {3: 1.0}

    def _case_reward(self, action: str, move_case: str, state: State) -> float:
        if action in {"N", "S", "E", "W"}:
            if move_case == "success":
                return -1.0
            if move_case == "slip":
                return -2.0
            return -5.0

        if action == "Stay":
            return -2.0

        if action == "Charge":
            if state.robot_pos == self.dock_pos:
                return -4.0 if state.battery >= self.battery_capacity else -1.0
            return -6.0

        if action in self.CLEANING_ACTIONS:
            if state.robot_pos == self.dock_pos:
                return -8.0

            dirt_now = int(state.dirt[self.cell_to_idx[state.robot_pos]])
            if action == "Wipe":
                if dirt_now == 1:
                    return 4.0
                if dirt_now == 3:
                    return 1.0
                return -3.0
            if action == "Mop":
                if dirt_now == 2:
                    return 5.0
                if dirt_now == 3:
                    return 2.0
                return -4.0
            if dirt_now == 0:
                return -6.0
            if dirt_now == 1:
                return 2.0
            if dirt_now == 2:
                return 3.0
            return 8.0

        return 0.0

    @staticmethod
    def _lock_action_code(action: str) -> int:
        return {"": 0, "Wipe": 1, "Mop": 2, "DeepClean": 3}.get(action, 0)

    def close(self) -> None:
        pass

    def render(self) -> None:
        pass


ensure_env_registered()
