"""VacuumCleaningEnv v2.

Update from v1:
- Expands the grid from 3x2 to 4x2.
- Keeps the same stochastic movement, battery, dirt levels, dock behavior,
  cleaning actions, and reward structure.
- Increases the explicit state space so tabular planning methods scale worse,
  while preserving the same MDP mechanics for comparison.
"""

import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.envs.registration import register, registry

Coord = Tuple[int, int]

@dataclass(frozen=True)
class State:
    robot_pos: Coord
    battery: int
    dirt: Tuple[int, ...]
    is_failure: bool = False
    lock_action: str = ""
    lock_remaining: int = 0

class VacuumCleaningEnvV2(gym.Env):
    metadata = {"render_modes": []}
    
    ACTIONS = ["N", "S", "E", "W", "Stay", "Wipe", "Mop", "DeepClean", "Charge"]
    CLEANING_ACTIONS = {"Wipe", "Mop", "DeepClean"}
    ACTION_DURATIONS = {
        "N": 1, "S": 1, "E": 1, "W": 1,
        "Stay": 1,
        "Wipe": 2, "Mop": 2, "DeepClean": 3,
        "Charge": 1,
    }
    
    def __init__(self, config: Optional[Dict] = None, render_mode: Optional[str] = None):
        if render_mode is not None and render_mode not in self.metadata.get("render_modes", []):
            raise ValueError(
                f"Invalid render_mode '{render_mode}'. "
                f"Supported modes: {self.metadata.get('render_modes', [])}"
            )
        self.render_mode = render_mode
        
        # Default configuration
        default_config = {
            "grid_rows": 4,
            "grid_cols": 2,
            "dock_position": [1, 1],
            "obstacle_position": [4, 2],
            "p_move": 0.9,
            "epsilon": 0.20,
            "eta_13": 0.25,
            "eta_23": 0.50,
            "random_seed": 12345,
            "initial_dirt_probs": {"q0": 0.4, "q1": 0.3, "q2": 0.2, "q3": 0.1},
            "rewards": {
                "step_cost": 1.0,
                "dirt_penalty_scale": 0.5,
                "depletion_penalty": 500.0,
            }
        }
        
        self.config = {**default_config, **(config or {})}
        
        # Grid setup
        self.grid_rows = self.config["grid_rows"]
        self.grid_cols = self.config["grid_cols"]
        
        self.cells: List[Coord] = [
            (x, y) for x in range(1, self.grid_rows + 1)
            for y in range(1, self.grid_cols + 1)
        ]
        self.cell_to_idx: Dict[Coord, int] = {cell: idx for idx, cell in enumerate(self.cells)}
        
        # Layout
        dock_cfg = self.config.get("dock_position", [1, 1])
        obstacle_cfg = self.config.get("obstacle_position", [3, 2])
        self.dock_pos = tuple(dock_cfg)
        self.obstacle_pos = tuple(obstacle_cfg)
        
        self.obstacle_set = {self.obstacle_pos}
        self.traversable_cells = [c for c in self.cells if c != self.obstacle_pos]
        self.variable_cells = [c for c in self.cells if c not in {self.dock_pos, self.obstacle_pos}]
        
        # Transition parameters
        self.p_move = self.config.get("p_move", 0.9)
        self.epsilon = self.config.get("epsilon", 0.20)
        self.eta_13 = self.config.get("eta_13", 0.25)
        self.eta_23 = self.config.get("eta_23", 0.50)
        
        # Rewards
        reward_cfg = self.config.get("rewards", {})
        self.step_cost = reward_cfg.get("step_cost", 1.0)
        self.dirt_penalty_scale = reward_cfg.get("dirt_penalty_scale", 0.5)
        self.depletion_penalty = reward_cfg.get("depletion_penalty", 500.0)
        
        # RNG
        self.random_seed = self.config.get("random_seed", 12345)
        
        # Initial dirt probabilities
        q_cfg = self.config.get("initial_dirt_probs", {"q0": 0.4, "q1": 0.3, "q2": 0.2, "q3": 0.1})
        q = np.array([q_cfg.get(f"q{i}", 0.0) for i in range(4)], dtype=float)
        q_sum = float(np.sum(q))
        self.initial_dirt_probs = (q / q_sum) if q_sum > 0 else np.array([0.25, 0.25, 0.25, 0.25])
        
        # Gymnasium spaces
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0] + [0] * len(self.cells) + [0, 0], dtype=np.float32),
            high=np.array(
                [self.grid_rows, self.grid_cols, 20, 1] + [3] * len(self.cells) + [3, 2],
                dtype=np.float32
            ),
            dtype=np.float32
        )
        
        # Action space
        self.action_space = spaces.Discrete(len(self.ACTIONS))
        
        # State tracking
        self._current_state: Optional[State] = None
        self._step_count = 0
        self._max_steps = 500
        
        # Caching for performance
        self._transition_cache: Dict[Tuple[State, str], List[Tuple[float, State, float]]] = {}
    
    def _make_state(self, robot_pos: Coord, battery: int, dirt: Tuple[int, ...], 
                    is_failure: bool = False, lock_action: str = "",
                    lock_remaining: int = 0) -> State:
        """Create a State object with validation."""
        if is_failure:
            return self._failure_state()
        if lock_remaining <= 0:
            lock_action = ""
            lock_remaining = 0
        return State(robot_pos, battery, dirt, is_failure, lock_action, lock_remaining)
    
    @staticmethod
    def _failure_state() -> State:
        return State((0, 0), 0, tuple(), True)
    
    def _is_inside(self, coord: Coord) -> bool:
        x, y = coord
        return 1 <= x <= self.grid_rows and 1 <= y <= self.grid_cols
    
    def enumerate_all_states(self) -> List[State]:
        all_states: List[State] = []
        
        # Enumerate all combinations of robot position, battery, and dirt map
        for robot_pos in self.traversable_cells:
            for battery in range(21):
                for dirt_levels in np.ndindex(*(4 for _ in self.variable_cells)):
                    dirt = [0] * len(self.cells)
                    for cell, level in zip(self.variable_cells, dirt_levels):
                        dirt[self.cell_to_idx[cell]] = int(level)
                    
                    base_state = self._make_state(robot_pos, battery, tuple(dirt))
                    all_states.append(base_state)

                    # In-progress cleaning actions are explicit states so that
                    # multi-step locked actions remain Markovian.
                    for action in sorted(self.CLEANING_ACTIONS):
                        for remaining in range(1, self.ACTION_DURATIONS[action]):
                            all_states.append(
                                self._make_state(
                                    robot_pos,
                                    battery,
                                    tuple(dirt),
                                    lock_action=action,
                                    lock_remaining=remaining,
                                )
                            )
        
        # Add failure state
        all_states.append(self._failure_state())
        
        return all_states
    
    def _state_to_obs(self, state: State) -> np.ndarray:
        if state.is_failure:
            return np.array(
                [0, 0, 0, 1] + [0] * len(self.cells) + [0, 0],
                dtype=np.float32,
            )

        x, y = state.robot_pos
        return np.array(
            [x, y, state.battery, 0]
            + list(state.dirt)
            + [self._lock_action_code(state.lock_action), state.lock_remaining],
            dtype=np.float32
        )
    
    def reset(self, seed: Optional[int] = None, 
              options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        if seed is not None:
            super().reset(seed=seed)
        elif getattr(self, "np_random", None) is None:
            super().reset(seed=self.random_seed)
        
        # Initialize random state
        battery = int(self.np_random.integers(0, 21))
        dirt = [0] * len(self.cells)
        
        for cell in self.cells:
            idx = self.cell_to_idx[cell]
            if cell == self.dock_pos or cell == self.obstacle_pos:
                dirt[idx] = 0
            else:
                dirt[idx] = int(self.np_random.choice([0, 1, 2, 3], p=self.initial_dirt_probs))
        
        self._current_state = self._make_state(self.dock_pos, battery, tuple(dirt))
        self._step_count = 0
        
        obs = self._state_to_obs(self._current_state)
        return obs, {}
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        if self._current_state is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        
        if not isinstance(action, (int, np.integer)):
            raise TypeError(f"Action must be int, got {type(action)}")
        
        if action < 0 or action >= len(self.ACTIONS):
            raise ValueError(f"Invalid action {action}. Must be in [0, {len(self.ACTIONS)-1}]")
        
        action_name = self.ACTIONS[action]
        actual_action_name = (
            self._current_state.lock_action
            if self._current_state.lock_remaining > 0
            else action_name
        )
        
        # Get next state from transition distribution
        next_state, reward = self._step_mpi(self._current_state, action_name)
        
        self._current_state = next_state
        self._step_count += 1
        
        obs = self._state_to_obs(next_state)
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
        }
        
        return obs, reward, terminated, truncated, info
    
    def _step_mpi(self, state: State, action: str) -> Tuple[State, float]:
        dist = self._get_transition_distribution(state, action)
        probs = np.array([p for p, _, _ in dist], dtype=float)
        probs /= probs.sum()
        
        idx = int(self.np_random.choice(len(dist), p=probs))
        _, next_state, reward = dist[idx]
        return next_state, float(reward)
    
    def _get_transition_distribution(self, state: State, action: str) \
            -> List[Tuple[float, State, float]]:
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

        outcomes = []
        at_dock = state.robot_pos == self.dock_pos
        
        # One Gym transition is now one elementary time step.
        if action == "Charge":
            next_battery = min(state.battery + 3, 20) if at_dock else state.battery
        else:
            next_battery = max(state.battery - 1, 0)
        
        dirt_dist = self._dirt_spontaneous_evolution(state.dirt, 1)
        
        for move_prob, next_pos, move_case in self._movement_outcomes(state.robot_pos, action):
            if move_prob <= 0:
                continue
            
            r_case = self._case_reward(action, move_case, state)
            
            for dirt_next, dirt_prob in dirt_dist.items():
                is_failure = (next_battery == 0) and (next_pos != self.dock_pos)
                
                next_state = (
                    self._failure_state() if is_failure
                    else self._make_state(next_pos, next_battery, dirt_next)
                )
                
                total_dirt = 0 if is_failure else sum(dirt_next)
                reward = (
                    r_case
                    - self.step_cost
                    - self.dirt_penalty_scale * total_dirt
                    - self.depletion_penalty * float(is_failure)
                )
                
                outcomes.append((move_prob * dirt_prob, next_state, reward))
        
        total_prob = sum(p for p, _, _ in outcomes)
        if total_prob <= 0:
            result = [(1.0, state, -self.step_cost)]
        else:
            result = [(p / total_prob, ns, r) for p, ns, r in outcomes]
        
        self._transition_cache[cache_key] = result
        return result

    def _start_cleaning_distribution(self, state: State, action: str) \
            -> List[Tuple[float, State, float]]:
        return self._cleaning_tick_distribution(
            state=state,
            action=action,
            remaining_before=self.ACTION_DURATIONS[action],
        )

    def _locked_cleaning_distribution(self, state: State) \
            -> List[Tuple[float, State, float]]:
        return self._cleaning_tick_distribution(
            state=state,
            action=state.lock_action,
            remaining_before=state.lock_remaining,
        )

    def _cleaning_tick_distribution(self, state: State, action: str,
                                    remaining_before: int) \
            -> List[Tuple[float, State, float]]:
        final_tick = remaining_before == 1
        next_battery = max(state.battery - 1, 0)
        dirt_before_evolution = (
            self._apply_cleaning(state.dirt, state.robot_pos, action)
            if final_tick else state.dirt
        )
        dirt_dist = self._dirt_spontaneous_evolution(
            dirt_before_evolution,
            1,
            excluded_cells={state.robot_pos},
        )
        r_case = self._case_reward(action, "none", state) if final_tick else 0.0

        outcomes = []
        for dirt_next, dirt_prob in dirt_dist.items():
            is_failure = (next_battery == 0) and (state.robot_pos != self.dock_pos)
            if is_failure:
                next_state = self._failure_state()
            elif final_tick:
                next_state = self._make_state(state.robot_pos, next_battery, dirt_next)
            else:
                next_state = self._make_state(
                    state.robot_pos,
                    next_battery,
                    dirt_next,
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

        total_prob = sum(p for p, _, _ in outcomes)
        if total_prob <= 0:
            return [(1.0, state, -self.step_cost)]
        return [(p / total_prob, ns, r) for p, ns, r in outcomes]
    
    def _movement_outcomes(self, pos: Coord, action: str) \
            -> List[Tuple[float, Coord, str]]:
        if action not in {"N", "S", "E", "W"}:
            return [(1.0, pos, "none")]
        
        x, y = pos
        if action == "N":
            target = (x - 1, y)
        elif action == "S":
            target = (x + 1, y)
        elif action == "E":
            target = (x, y + 1)
        else:  # "W"
            target = (x, y - 1)
        
        # Check validity
        if not self._is_inside(target) or target in self.obstacle_set:
            return [(1.0, pos, "bump")]
        
        return [
            (self.p_move, target, "success"),
            (1.0 - self.p_move, pos, "slip"),
        ]
    
    def _apply_cleaning(self, dirt: Tuple[int, ...], robot_pos: Coord, 
                       action: str) -> Tuple[int, ...]:
        """Apply cleaning effect based on action and current dirt level."""
        if action not in {"Wipe", "Mop", "DeepClean"}:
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
        elif action == "DeepClean":
            if current in {1, 2, 3}:
                out[idx] = 0
        
        return tuple(out)
    
    def _dirt_spontaneous_evolution(self, dirt: Tuple[int, ...], 
                                    steps: int,
                                    excluded_cells: Optional[set] = None) \
            -> Dict[Tuple[int, ...], float]:
        dist: Dict[Tuple[int, ...], float] = {dirt: 1.0}
        
        for _ in range(steps):
            next_dist: Dict[Tuple[int, ...], float] = {}
            
            for current_dirt, prob in dist.items():
                step_dist = self._dirt_one_step_distribution(current_dirt, excluded_cells)
                for next_dirt, step_prob in step_dist.items():
                    next_dist[next_dirt] = next_dist.get(next_dirt, 0.0) + prob * step_prob
            
            dist = next_dist
        
        return dist
    
    def _dirt_one_step_distribution(self, dirt: Tuple[int, ...],
                                    excluded_cells: Optional[set] = None) \
            -> Dict[Tuple[int, ...], float]:
        dist: Dict[Tuple[int, ...], float] = {dirt: 1.0}
        excluded_cells = excluded_cells or set()
        
        for cell in self.variable_cells:
            if cell in excluded_cells:
                continue
            idx = self.cell_to_idx[cell]
            next_dist: Dict[Tuple[int, ...], float] = {}
            
            for current_dirt, prob in dist.items():
                level = int(current_dirt[idx])
                transitions = self._tile_transition_probs(level)
                
                for next_level, trans_prob in transitions.items():
                    mod = list(current_dirt)
                    mod[idx] = next_level
                    mod_t = tuple(mod)
                    next_dist[mod_t] = next_dist.get(mod_t, 0.0) + prob * trans_prob
            
            dist = next_dist
        
        # Enforce clean constraints
        final: Dict[Tuple[int, ...], float] = {}
        for current_dirt, prob in dist.items():
            mod = list(current_dirt)
            mod[self.cell_to_idx[self.dock_pos]] = 0
            mod[self.cell_to_idx[self.obstacle_pos]] = 0
            mod_t = tuple(mod)
            final[mod_t] = final.get(mod_t, 0.0) + prob
        
        return final
    
    def _tile_transition_probs(self, level: int) -> Dict[int, float]: 
        if level == 0:
            return {0: 1.0 - self.epsilon, 1: 0.55 * self.epsilon,
                   2: 0.30 * self.epsilon, 3: 0.15 * self.epsilon}
        elif level == 1:
            return {1: 1.0 - self.eta_13, 3: self.eta_13}
        elif level == 2:
            return {2: 1.0 - self.eta_23, 3: self.eta_23}
        else:  # level == 3
            return {3: 1.0}
    
    def _case_reward(self, action: str, move_case: str, state: State) -> float:
        if action in {"N", "S", "E", "W"}:
            if move_case == "success":
                return -1.0
            elif move_case == "slip":
                return -2.0
            else:  # "bump"
                return -5.0
        
        if action == "Stay":
            return -2.0
        
        if action == "Charge":
            if state.robot_pos == self.dock_pos:
                return -4.0 if state.battery >= 20 else -1.0
            return -6.0
        
        if action in {"Wipe", "Mop", "DeepClean"}:
            if state.robot_pos == self.dock_pos:
                return -8.0
            
            dirt_now = int(state.dirt[self.cell_to_idx[state.robot_pos]])
            
            if action == "Wipe":
                if dirt_now == 1:
                    return 4.0
                elif dirt_now == 3:
                    return 1.0
                else:
                    return -3.0
            elif action == "Mop":
                if dirt_now == 2:
                    return 5.0
                elif dirt_now == 3:
                    return 2.0
                else:
                    return -4.0
            else:  # "DeepClean"
                if dirt_now == 0:
                    return -6.0
                elif dirt_now == 1:
                    return 2.0
                elif dirt_now == 2:
                    return 3.0
                else:
                    return 8.0
        
        return 0.0

    @staticmethod
    def _lock_action_code(action: str) -> int:
        return {"": 0, "Wipe": 1, "Mop": 2, "DeepClean": 3}.get(action, 0)
    
    def close(self):
        pass
    
    def render(self):
        pass

ENV_ID = "VacuumCleaner-v2"

if ENV_ID not in registry:
    register(
        id=ENV_ID,
        entry_point="env_v2:VacuumCleaningEnvV2",
        order_enforce=False,
        disable_env_checker=True,
    )
