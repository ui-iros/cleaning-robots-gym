"""Diagnostic battery intervention on identical state; not a benchmark result."""
import copy
import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from scale50_diagnostics import load_env
from trace_last_policy import load_actor

root = Path(__file__).resolve().parent
folder = next((root/'logs/kaggle/lowbattery_curriculum/p5').rglob('manifest.json')).parent
cfg = json.loads((folder/'manifest.json').read_text())['config']
cfg.update(replay_probability=0., max_steps=40000, initial_battery=(100.,100.))
ns = load_env((folder/'source_snapshot.py').read_text())
env = ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**cfg))
torch.set_num_threads(1)
predict = load_actor(folder/'last_model.zip')
obs, _ = env.reset(seed=2026)
for step in range(1,30001):
    action, _ = predict(obs)
    if action == 6:
        break
    obs, _, _, _, _ = env.step(action)
else:
    raise RuntimeError('No Stay state found')
snapshot = copy.deepcopy(env)
result = dict(first_stay_step=step,position=env.pos,battery=env.battery,
              dirt=float(sum(env.dirt.values())),battery_sweep=[],branches=[])
for battery in [env.battery,10.,15.,20.,40.,60.,80.,100.]:
    branch = copy.deepcopy(snapshot)
    branch.battery = battery
    changed = np.flatnonzero(branch._obs() != snapshot._obs()).tolist()
    assert all(i == 2 for i in changed)
    action, probs = predict(branch._obs())
    result['battery_sweep'].append(dict(battery=battery,action=env.ACTIONS[action],
        probabilities=dict(zip(env.ACTIONS,map(float,probs)))))
for label,battery in [('original',snapshot.battery),('full',100.)]:
    branch = copy.deepcopy(snapshot)
    branch.battery = battery
    actions, visits = Counter(), Counter()
    blocked = away = 0
    rows = []
    for t in range(1,10001):
        a, _ = predict(branch._obs())
        visits[branch.pos] += 1
        actions[branch.ACTIONS[a]] += 1
        away += int(a == 5 and branch.pos != branch.dock)
        _, _, _, _, info = branch.step(a)
        blocked += int(info['blocked'])
        if t in (1000,5000,10000):
            rows.append(dict(extra_steps=t,dirt=float(sum(branch.dirt.values())),
                battery=branch.battery,position=branch.pos,actions=dict(actions),
                unique_cells=len(visits),blocked=blocked,away_charge=away,
                depletions=branch.depletions))
    result['branches'].append(dict(label=label,checkpoints=rows))
out = root/'reports/lowbattery_curriculum/p5_battery_counterfactual.json'
out.write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
