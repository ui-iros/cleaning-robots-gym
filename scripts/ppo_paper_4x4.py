"""PPO experiment using the main CleaningRobots-v0 with a 4x4 paper setup."""
from pathlib import Path

from ppo import PPOConfig, run_ppo_experiment


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    run_ppo_experiment(
        num_episodes=100,
        steps_per_episode=100,
        eval_episodes=20,
        output_dir=root / "logs" / "ppo_paper_4x4",
        config=PPOConfig(
            seed=12345,
            reward_clip=None,
            env_config={
                "grid_rows": 4,
                "grid_cols": 4,
                "battery_capacity": 30,
                "initial_battery": 30,
                "charge_amount": 5,
                "max_steps": 100,
                "dock_position": [1, 1],
                "obstacle": {"mode": "fixed", "count": 1, "positions": [[3, 3]]},
                "p_move": 1.0,
                "dirt_dynamics": {"rho0": 0.0, "rho1": 0.0, "rho2": 0.0, "rho3": 0.0},
                "initial_dirt_probs": {"q0": 0.75, "q1": 0.20, "q2": 0.05, "q3": 0.0},
                "terminate_on_clean": True,
                "rewards": {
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
                    "reloc_penalty": 600.0,
                },
            },
        ),
    )


if __name__ == "__main__":
    main()
