"""Small paper-aligned Cleaning Robots MDP for manual experiments.

The implementation deliberately favors readability over performance.  It
models the paper state as (g, b, z, delta), where z is the local 3x3 status
vector and delta is the scaled relative dock distance.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np

Coord = Tuple[int, int]


@dataclass(frozen=True)
class PaperState:
    # Full simulator variables.  z and delta are derived from these variables.
    g: Coord
    b: float
    dirt: Tuple[float, ...]
    obstacles: Tuple[Coord, ...]
    z: Tuple[float, ...]
    delta: Tuple[int, int]


class PaperCleaningEnv:
    ACTIONS = ("N", "S", "E", "W", "Stay", "Clean", "Charge")
    # Paper order: self, N, E, S, W, NW, NE, SE, SW.
    OFFSETS = ((0, 0), (-1, 0), (0, 1), (1, 0), (0, -1),
               (-1, -1), (-1, 1), (1, 1), (1, -1))

    def __init__(self, config: Dict | None = None, seed: int = 12345):
        cfg = {
            "rows": 4, "cols": 4, "dock": (1, 1), "battery_max": 30.0,
            "dmax": 1.0, "delta_max": 3, "p_move": 1.0,
            "move_consumption": 1.0, "stay_consumption": 0.5,
            "clean_consumption": 2.0, "charge_amount": 5.0,
            "clean_amount": 0.25, "dirt_increment_mean": 0.0,
            "obstacles": ((3, 3),), "max_steps": 100,
            "terminate_on_clean": True,
            "step_cost": 1.0, "move_cost": 1.0, "slip_cost": 2.0,
            "bump_cost": 5.0, "idle_cost": 2.0, "clean_cost": 2.0,
            "waste_cost": 4.0, "dock_clean_cost": 8.0,
            "charge_scale": 0.8, "charge_cost": 1.0,
            "full_charge_cost": 5.0, "away_charge_cost": 10.0,
            "clean_weight": 30.0, "return_weight": 2.0,
            "low_battery": 7.5, "relocation_cost": 600.0,
        }
        cfg.update(config or {})
        self.cfg = cfg
        self.rows, self.cols = int(cfg["rows"]), int(cfg["cols"])
        self.dock = tuple(cfg["dock"])
        self.obstacles = tuple(tuple(x) for x in cfg["obstacles"])
        self.cells = [(r, c) for r in range(1, self.rows + 1)
                      for c in range(1, self.cols + 1)]
        self.clean_cells = [x for x in self.cells if x != self.dock and x not in self.obstacles]
        self.rng = np.random.default_rng(seed)
        self.state: PaperState | None = None
        self.steps = 0

    def reset(self, dirt: Dict[Coord, float] | None = None, battery: float | None = None):
        values = [0.0] * len(self.cells)
        dirt = dirt or {self.clean_cells[0]: 1.0}
        for cell, value in dirt.items():
            values[self.cells.index(cell)] = float(np.clip(value, 0.0, self.cfg["dmax"]))
        self.steps = 0
        self.state = self._make_state(self.dock, self.cfg["battery_max"] if battery is None else battery, tuple(values))
        return self.observation(), {"state": self.state}

    def step(self, action: int | str):
        if self.state is None:
            raise RuntimeError("Call reset() first")
        name = self.ACTIONS[action] if isinstance(action, (int, np.integer)) else action
        old = self.state
        old_distance = self._distance_score(old.g)
        b = old.b
        dirt = list(old.dirt)
        proposed = old.g
        move_case = "none"

        if name in {"N", "S", "E", "W"}:
            delta = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}[name]
            target = (old.g[0] + delta[0], old.g[1] + delta[1])
            b = max(0.0, b - self.cfg["move_consumption"])
            if target not in self.cells or target in self.obstacles:
                move_case = "bump"
            elif self.rng.random() <= self.cfg["p_move"]:
                proposed, move_case = target, "success"
            else:
                move_case = "slip"
        elif name == "Stay":
            b = max(0.0, b - self.cfg["stay_consumption"])
        elif name == "Clean":
            b = max(0.0, b - self.cfg["clean_consumption"])
            idx = self.cells.index(old.g)
            if old.g != self.dock and old.g not in self.obstacles:
                dirt[idx] = max(0.0, dirt[idx] - self.cfg["clean_amount"])
        elif name == "Charge" and old.g == self.dock:
            b = min(self.cfg["battery_max"], b + self.cfg["charge_amount"])

        # Paper transition order: action effect, then exogenous dirt, then relocation.
        if self.cfg["dirt_increment_mean"] > 0:
            for cell in self.clean_cells:
                idx = self.cells.index(cell)
                dirt[idx] = min(self.cfg["dmax"], dirt[idx] + self.rng.exponential(self.cfg["dirt_increment_mean"]))
        relocated = b <= 0 and proposed != self.dock
        final_pos = self.dock if relocated else proposed
        new = self._make_state(final_pos, b, tuple(dirt))
        reward, reward_breakdown = self._reward(old, new, name, move_case, old_distance, relocated)
        self.state = new
        self.steps += 1
        terminated = bool(self.cfg.get("terminate_on_clean", False) and sum(new.dirt) <= 1e-9)
        truncated = self.steps >= self.cfg["max_steps"]
        info = {
            "action": name,
            "move_case": move_case,
            "relocated": relocated,
            "state": new,
            "remaining_dirt": sum(new.dirt),
            "reward_breakdown": reward_breakdown,
        }
        return self.observation(), float(reward), terminated, truncated, info

    def render_ascii(self) -> str:
        """Return a small human-readable map for manual debugging."""
        if self.state is None:
            raise RuntimeError("Call reset() first")
        lines = []
        for row in range(1, self.rows + 1):
            cells = []
            for col in range(1, self.cols + 1):
                cell = (row, col)
                if cell == self.state.g:
                    mark = "R"
                elif cell == self.dock:
                    mark = "D"
                elif cell in self.obstacles:
                    mark = "X"
                else:
                    level = self.state.dirt[self.cells.index(cell)]
                    mark = "." if level <= 0 else ("l" if level < 0.4 else ("m" if level < 0.8 else "H"))
                cells.append(mark)
            lines.append(" ".join(cells))
        return "\n".join(lines)

    def observation(self) -> np.ndarray:
        if self.state is None:
            raise RuntimeError("Call reset() first")
        # Paper state order: (g, b, z, delta).  The two coordinates of g are
        # included because the paper defines them as part of the state, even
        # though z and delta also provide local/directional information.
        return np.asarray([*self.state.g, self.state.b, *self.state.z, *self.state.delta], dtype=np.float32)

    def _make_state(self, g: Coord, b: float, dirt: Tuple[float, ...]) -> PaperState:
        z = tuple(self._status((g[0] + dr, g[1] + dc), dirt) for dr, dc in self.OFFSETS)
        return PaperState(g, float(b), dirt, self.obstacles, z, self._relative_delta(g))

    def _status(self, cell: Coord, dirt: Tuple[float, ...]) -> float:
        if cell not in self.cells or cell in self.obstacles:
            return -1.0  # Blocked
        if cell == self.dock:
            return -2.0  # Dock; numeric encoding is only for this baseline
        return float(dirt[self.cells.index(cell)])

    def _relative_delta(self, g: Coord) -> Tuple[int, int]:
        # Coordinates follow the repository convention: row increases south,
        # column increases east.  Scale each axis to [-delta_max, delta_max].
        dmax = int(self.cfg["delta_max"])
        denom_r, denom_c = max(1, self.rows - 1), max(1, self.cols - 1)
        return (int(np.sign(self.dock[0] - g[0]) * np.ceil(dmax * abs(self.dock[0] - g[0]) / denom_r)),
                int(np.sign(self.dock[1] - g[1]) * np.ceil(dmax * abs(self.dock[1] - g[1]) / denom_c)))

    def _distance_score(self, g: Coord) -> int:
        return abs(self._relative_delta(g)[0]) + abs(self._relative_delta(g)[1])

    def _reward(self, old, new, action, move_case, old_distance, relocated):
        c = self.cfg
        breakdown = {
            "step_cost": -c["step_cost"],
            "movement": 0.0,
            "idle": 0.0,
            "cleaning": 0.0,
            "charging": 0.0,
            "return": 0.0,
            "relocation": 0.0,
        }
        if action in {"N", "S", "E", "W"}:
            breakdown["movement"] -= c["move_cost"]
            breakdown["movement"] -= c["slip_cost"] if move_case == "slip" else 0
            breakdown["movement"] -= c["bump_cost"] if move_case == "bump" else 0
        elif action == "Stay":
            breakdown["idle"] -= c["idle_cost"]
        elif action == "Clean":
            if old.g == self.dock:
                breakdown["cleaning"] -= c["clean_cost"] + c["dock_clean_cost"]
            else:
                removed = old.dirt[self.cells.index(old.g)] - new.dirt[self.cells.index(old.g)]
                breakdown["cleaning"] += (c["clean_weight"] * (removed / c["dmax"]) - c["clean_cost"]
                                           if removed > 0 else -c["clean_cost"] - c["waste_cost"])
        elif action == "Charge":
            if old.g != self.dock:
                breakdown["charging"] -= c["charge_cost"] + c["away_charge_cost"]
            elif old.b >= c["battery_max"]:
                breakdown["charging"] -= c["charge_cost"] + c["full_charge_cost"]
            else:
                breakdown["charging"] += c["charge_scale"] * (new.b - old.b) - c["charge_cost"]
        if relocated:
            breakdown["relocation"] -= c["relocation_cost"]
        elif old.b <= c["low_battery"]:
            breakdown["return"] += c["return_weight"] * (old_distance - self._distance_score(new.g))
        return sum(breakdown.values()), breakdown
