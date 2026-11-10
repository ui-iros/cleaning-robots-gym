"""Shared paper-style configurations used by experiment runners."""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, Iterable


PAPER_OBSTACLES = [[2, 4], [3, 6], [4, 2], [5, 5], [6, 3]]
SMALL_OBSTACLES = [[2, 3], [3, 2]]

PAPER_REWARDS: Dict[str, float] = {
    "move_cost": 1.0,
    "clean_cost": 2.0,
    "waste_penalty": 4.0,
    "dock_clean_penalty": 8.0,
    "charge_cost": 1.0,
    "full_charge_penalty": 5.0,
    "away_charge_penalty": 10.0,
    "alpha_1": 30.0,
    "alpha_2": 40.0,
    "alpha_3": 50.0,
    "alpha_charge": 0.8,
    "lambda_return": 2.0,
    "alpha_global": 10.0,
    "low_battery_threshold": 25,
    "reloc_penalty": 600.0,
}


def make_paper_config(
    grid_size: int = 7,
    *,
    stochastic: bool = True,
    reward_overrides: Dict[str, Any] | None = None,
    max_steps: int = 500,
    dirt_rate_scale: float = 1.0,
) -> Dict[str, Any]:
    """Build an isolated, paper-style discrete-dirt configuration.

    The paper layout is retained for grids >= 7. The 4x4 fallback is only for
    small-scale validation because the paper reports a 7x7 benchmark.
    """
    grid_size = int(grid_size)
    if grid_size < 4:
        raise ValueError("grid_size must be at least 4 for the benchmark layouts")
    obstacles = PAPER_OBSTACLES if grid_size >= 7 else SMALL_OBSTACLES
    dirt_rate_scale = float(dirt_rate_scale)
    if dirt_rate_scale < 0:
        raise ValueError("dirt_rate_scale must be nonnegative")
    config: Dict[str, Any] = {
        "grid_rows": grid_size,
        "grid_cols": grid_size,
        "dirt_mode": "discrete",
        "battery_capacity": 100,
        "charge_amount": 5,
        "max_steps": int(max_steps),
        "dock_position": [1, 1],
        "obstacle": {
            "mode": "fixed",
            "count": len(obstacles),
            "positions": deepcopy(obstacles),
        },
        "p_move": 0.9 if stochastic else 1.0,
        "dirt_dynamics": (
            {"rho0": 0.003 * dirt_rate_scale,
             "rho1": 0.002 * dirt_rate_scale,
             "rho2": 0.001 * dirt_rate_scale,
             "rho3": 0.0}
            if stochastic
            else {"rho0": 0.0, "rho1": 0.0, "rho2": 0.0, "rho3": 0.0}
        ),
        # Journal/paper initial dirt distribution: mostly clean cells, with
        # decreasing probability for higher dirt levels.
        "initial_dirt_probs": {"q0": 0.70, "q1": 0.20, "q2": 0.08, "q3": 0.02},
        "terminate_on_clean": False,
        "rewards": deepcopy(PAPER_REWARDS),
    }
    if reward_overrides:
        config["rewards"].update(reward_overrides)
    return config


def supported_grid_sizes(sizes: Iterable[int] = (4, 7, 10)) -> tuple[int, ...]:
    """Validate and return the grid sizes used by mixed-grid experiments."""
    result = tuple(sorted({int(size) for size in sizes}))
    if not result or any(size < 4 for size in result):
        raise ValueError("mixed-grid sizes must be non-empty and at least 4")
    return result
