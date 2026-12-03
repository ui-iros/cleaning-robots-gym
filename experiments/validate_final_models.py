from pathlib import Path
from stable_baselines3 import PPO

roots = [
    Path('experiments/logs/final_runs/static_4x4/seed_0'),
    Path('experiments/logs/final_runs/static_7x7/seed_0'),
    Path('experiments/logs/final_runs/dynamic_4x4/seed_0'),
    Path('experiments/logs/final_runs/dynamic_7x7/seed_0'),
]
for root in roots:
    model_path = next(root.rglob('last_model.zip'))
    model = PPO.load(str(model_path), device='cpu')
    print(f'{model_path}: obs={model.observation_space}, action={model.action_space}, policy={type(model.policy).__name__}')
