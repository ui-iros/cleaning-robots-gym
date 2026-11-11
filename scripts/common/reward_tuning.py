"""Controlled reward-parameter tuning under a linear-scaling assumption.

This is an exploratory tuning utility. It does not replace the paper baseline.
The baseline values are multiplied by explicit priority factors so that the
effect of a change can be reported and reproduced.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict

from scripts.common.paper_config import PAPER_REWARDS


def linear_reward_profile(
    *,
    cleaning_priority: float = 1.0,
    battery_priority: float = 1.0,
    exploration_priority: float = 1.0,
    global_priority: float = 1.0,
    battery_threshold: int = 25,
) -> Dict[str, Any]:
    """Return reward overrides using linear scaling from paper values.

    Interpretation:
      * cleaning_priority scales local cleaning and global cleanliness credit;
      * battery_priority scales return-to-dock shaping;
      * exploration_priority is retained for API compatibility but does not
        alter the paper reward because no idle/step cost is defined;
      * battery_threshold is explicit because it is a state trigger, not a
        reward magnitude.

    For example, ``battery_priority=2`` changes lambda_return from 2 to 4,
    while leaving the paper's cleaning rewards and relocation penalty intact.
    Factors are bounded to prevent accidental extreme reward scales.
    """
    factors = {
        "cleaning_priority": float(cleaning_priority),
        "battery_priority": float(battery_priority),
        "exploration_priority": float(exploration_priority),
        "global_priority": float(global_priority),
    }
    if any(value <= 0.0 or value > 3.0 for value in factors.values()):
        raise ValueError("priority factors must be in the interval (0, 3]")
    if not 0 <= int(battery_threshold) <= 100:
        raise ValueError("battery_threshold must be between 0 and 100")

    overrides = deepcopy(PAPER_REWARDS)
    for key in ("alpha_1", "alpha_2", "alpha_3"):
        overrides[key] *= factors["cleaning_priority"]
    overrides["alpha_global"] *= factors["global_priority"]
    overrides["lambda_return"] *= factors["battery_priority"]
    overrides["low_battery_threshold"] = int(battery_threshold)
    return overrides


def success_focused_7x7_profile() -> Dict[str, Any]:
    """A conservative exploratory profile for deterministic 7x7 training."""
    return linear_reward_profile(
        cleaning_priority=1.0,
        battery_priority=2.0,
        exploration_priority=1.0,
        global_priority=1.0,
        battery_threshold=35,
    )


def stronger_return_7x7_profile() -> Dict[str, Any]:
    """Second controlled candidate: earlier and stronger dock-return signal."""
    return linear_reward_profile(
        cleaning_priority=1.0,
        battery_priority=3.0,
        exploration_priority=1.0,
        global_priority=1.0,
        battery_threshold=45,
    )


def coverage_seek_7x7_profile() -> Dict[str, Any]:
    """Exploratory profile rewarding movement into visibly dirty cells."""
    overrides = linear_reward_profile(
        cleaning_priority=1.25,
        battery_priority=3.0,
        exploration_priority=1.0,
        global_priority=1.25,
        battery_threshold=45,
    )
    overrides["visible_dirt_reward"] = 3.0
    return overrides


def battery_reserve_7x7_profile() -> Dict[str, Any]:
    """Exploratory obstacle-aware battery reserve profile."""
    overrides = stronger_return_7x7_profile()
    overrides["battery_return_margin"] = 5.0
    overrides["emergency_return_penalty"] = 8.0
    return overrides


def pure_ppo_7x7_profile() -> Dict[str, Any]:
    """Pure-PPO candidate: raw rewards, stronger global signal, safer battery.

    This keeps the paper observation unchanged. The values are tunable
    experiment parameters, not a change to the environment state model.
    """
    overrides = stronger_return_7x7_profile()
    overrides["alpha_global"] = 60.0
    overrides["full_charge_penalty"] = 8.0
    overrides["visible_dirt_reward"] = 1.5
    overrides["unvisited_cell_reward"] = 2.0
    # Small terminal completion signal. A large value is too sparse and
    # destabilizes raw-reward PPO because it appears only at the horizon.
    overrides["unfinished_dirt_penalty"] = 2.0
    overrides["leave_dirty_penalty"] = 4.0
    overrides["battery_return_margin"] = 5.0
    overrides["emergency_return_penalty"] = 8.0
    return overrides


def coverage_focused_7x7_profile() -> Dict[str, Any]:
    """Stronger pure-PPO coverage candidate for the deterministic 7x7 task."""
    overrides = pure_ppo_7x7_profile()
    overrides["unvisited_cell_reward"] = 3.0
    overrides["leave_dirty_penalty"] = 8.0
    return overrides


def coverage_terminal2_7x7_profile() -> Dict[str, Any]:
    """Coverage profile with a moderate remaining-dirt horizon penalty."""
    overrides = coverage_focused_7x7_profile()
    overrides["unfinished_dirt_penalty"] = 2.0
    return overrides


def dynamic_7x7_profile() -> Dict[str, Any]:
    """Dynamic-dirt profile that discourages perimeter-only patrols."""
    overrides = coverage_terminal2_7x7_profile()
    overrides["visible_dirt_reward"] = 4.0
    overrides["center_exploration_reward"] = 1.5
    overrides["nearby_dirt_reward"] = 5.0
    return overrides


def adaptive_reward_profile(
    grid_size: int,
    *,
    reference_grid: int = 7,
    base_profile: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Scale travel-related reward costs linearly with grid side length."""
    grid_size = int(grid_size)
    reference_grid = int(reference_grid)
    if grid_size < 4 or reference_grid < 4:
        raise ValueError("grid sizes must be at least 4")
    scale = grid_size / reference_grid
    overrides = deepcopy(base_profile or coverage_terminal2_7x7_profile())
    for key in ("move_cost", "charge_cost", "away_charge_penalty", "lambda_return"):
        overrides[key] = float(overrides[key]) * scale
    overrides["reloc_penalty"] = float(overrides["reloc_penalty"]) * scale
    overrides["low_battery_threshold"] = int(round(overrides["low_battery_threshold"] * scale))
    return overrides


def nondyn_7x7_six_action_profile() -> Dict[str, Any]:
    """Six-action deterministic profile focused on central coverage."""
    overrides = coverage_terminal2_7x7_profile()
    overrides["full_charge_penalty"] = 8.0
    overrides["unvisited_cell_reward"] = 4.0
    overrides["leave_dirty_penalty"] = 10.0
    overrides["center_exploration_reward"] = 2.0
    overrides["nearby_dirt_reward"] = 5.0
    return overrides


def nondyn_clean_priority_profile() -> Dict[str, Any]:
    """Nondynamic candidate with stronger local/global cleaning feedback."""
    overrides = nondyn_7x7_six_action_profile()
    overrides["alpha_1"] = 45.0
    overrides["alpha_2"] = 60.0
    overrides["alpha_3"] = 75.0
    overrides["alpha_global"] = 80.0
    return overrides


def nondyn_movement_cost_profile() -> Dict[str, Any]:
    """Cleaning-priority profile with a larger paper movement cost."""
    overrides = nondyn_clean_priority_profile()
    overrides["move_cost"] = 2.0
    return overrides


def nondyn_coverage_profile() -> Dict[str, Any]:
    """Movement-cost profile with stronger reward-only coverage guidance."""
    overrides = nondyn_movement_cost_profile()
    overrides["unvisited_cell_reward"] = 10.0
    overrides["center_exploration_reward"] = 5.0
    overrides["nearby_dirt_reward"] = 8.0
    overrides["leave_dirty_penalty"] = 15.0
    return overrides


def nondyn_safe_coverage_profile() -> Dict[str, Any]:
    """Coverage profile with stronger reward for returning before depletion."""
    overrides = nondyn_coverage_profile()
    overrides["lambda_return"] = 10.0
    overrides["low_battery_threshold"] = 55
    overrides["battery_return_margin"] = 10.0
    overrides["emergency_return_penalty"] = 15.0
    return overrides


def nondyn_safe_full_charge_profile() -> Dict[str, Any]:
    """Safe coverage profile that more strongly discourages full charging."""
    overrides = nondyn_safe_coverage_profile()
    overrides["full_charge_penalty"] = 20.0
    return overrides


def adaptive_dynamic_clean_profile(grid_size: int) -> Dict[str, Any]:
    """Adaptive dynamic profile with stronger cleanliness feedback."""
    overrides = adaptive_reward_profile(
        grid_size,
        base_profile=nondyn_safe_full_charge_profile(),
    )
    overrides["alpha_1"] = 60.0
    overrides["alpha_2"] = 80.0
    overrides["alpha_3"] = 100.0
    overrides["alpha_global"] = 120.0
    overrides["unfinished_dirt_penalty"] = 5.0
    overrides["leave_dirty_penalty"] = 20.0
    return overrides


def adaptive_dynamic_minimal_shaping_profile(grid_size: int) -> Dict[str, Any]:
    """Adaptive dynamic profile with only small, non-redundant guidance.

    The paper cleaning, global-cleanliness, charging, and return terms remain
    unchanged.  Extra movement bonuses are deliberately removed or reduced so
    that revisiting the same cells cannot become more profitable than cleaning.
    """
    overrides = adaptive_reward_profile(
        grid_size,
        base_profile=nondyn_safe_full_charge_profile(),
    )
    overrides["leave_dirty_penalty"] = 0.0
    overrides["visible_dirt_reward"] = 1.0
    overrides["nearby_dirt_reward"] = 0.0
    overrides["center_exploration_reward"] = 0.0
    overrides["unvisited_cell_reward"] = 3.0
    return overrides


def adaptive_dynamic_coverage_profile(grid_size: int) -> Dict[str, Any]:
    """Adaptive dynamic profile prioritizing coverage without loop bonuses."""
    overrides = adaptive_reward_profile(
        grid_size,
        base_profile=nondyn_safe_full_charge_profile(),
    )
    overrides["leave_dirty_penalty"] = 0.0
    overrides["visible_dirt_reward"] = 2.0
    overrides["nearby_dirt_reward"] = 0.0
    overrides["center_exploration_reward"] = 0.0
    overrides["unvisited_cell_reward"] = 10.0
    return overrides


def adaptive_core_only_profile(grid_size: int) -> Dict[str, Any]:
    """Adaptive profile using only paper reward components.

    All auxiliary movement/coverage shaping terms are disabled.  This keeps
    the experiment focused on tuning the paper's core reward terms.
    """
    overrides = adaptive_reward_profile(
        grid_size,
        base_profile=nondyn_safe_full_charge_profile(),
    )
    for key in (
        "leave_dirty_penalty",
        "visible_dirt_reward",
        "nearby_dirt_reward",
        "center_exploration_reward",
        "unvisited_cell_reward",
    ):
        # These are not part of the paper reward.  Remove them instead of
        # serializing inactive zero-valued fields into experiment configs.
        overrides.pop(key, None)
    return overrides


def adaptive_core_tuned_profile(grid_size: int) -> Dict[str, Any]:
    """Core-only candidate with stronger cleaning credit and cheaper travel."""
    overrides = adaptive_core_only_profile(grid_size)
    overrides["move_cost"] = 0.5 * (int(grid_size) / 7.0)
    overrides["alpha_1"] = 90.0
    overrides["alpha_2"] = 120.0
    overrides["alpha_3"] = 150.0
    overrides["alpha_global"] = 240.0
    return overrides


def adaptive_core_explore_profile(grid_size: int) -> Dict[str, Any]:
    """Core-only candidate removing movement cost while preserving clean credit."""
    overrides = adaptive_core_tuned_profile(grid_size)
    overrides["move_cost"] = 0.0
    overrides["alpha_global"] = 300.0
    # Charging is only useful at the dock.  A stronger explicit cost makes
    # the invalid away-from-dock action unattractive during transfer tests.
    overrides["away_charge_penalty"] = 10.0 * (int(grid_size) / 7.0)
    return overrides


def adaptive_core_dynamic_profile(grid_size: int, dirt_rate_scale: float) -> Dict[str, Any]:
    """Dynamic core profile with a small cost for aimless movement.

    The previous dynamic profile used zero movement cost, which made
    perimeter loops and back-and-forth motion cost-free.  A small scaled
    movement cost preserves exploration while giving PPO a reason to prefer
    shorter coverage paths.
    """
    overrides = adaptive_core_only_profile(grid_size)
    scale = float(grid_size) / 7.0
    # A small movement cost makes repeated bump/loop actions costly while
    # preserving enough incentive to reach remote cells.
    overrides["move_cost"] = 0.25 * scale
    overrides["alpha_1"] = 90.0
    overrides["alpha_2"] = 120.0
    overrides["alpha_3"] = 150.0
    overrides["alpha_global"] = 300.0
    # Keep the previously stable battery shaping; only movement gets a small
    # cost to suppress cost-free back-and-forth loops.
    overrides["lambda_return"] = 10.0 * scale
    overrides["low_battery_threshold"] = int(round(55 * scale))
    overrides["battery_return_margin"] = 10.0 * scale
    overrides["emergency_return_penalty"] = 15.0 * scale
    return overrides


def core_dynamic_profile() -> Dict[str, Any]:
    """Fixed-reward dynamic profile without adaptive or return shaping terms."""
    overrides = deepcopy(PAPER_REWARDS)
    overrides.update({
        "move_cost": 0.25,
        "alpha_1": 90.0,
        "alpha_2": 120.0,
        "alpha_3": 150.0,
        "alpha_global": 300.0,
    })
    # Return-to-dock reward is intentionally removed.  The policy must learn
    # battery behavior from battery, relative dock direction, and depletion.
    for key in (
        "lambda_return",
        "low_battery_threshold",
        "battery_return_margin",
        "emergency_return_penalty",
        "leave_dirty_penalty",
        "visible_dirt_reward",
        "nearby_dirt_reward",
        "center_exploration_reward",
        "unvisited_cell_reward",
    ):
        overrides.pop(key, None)
    return overrides
