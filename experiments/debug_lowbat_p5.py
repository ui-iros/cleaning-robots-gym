"""Frozen last-policy evaluation; normal reset, no curriculum or forced actions."""
import json
from collections import Counter
from pathlib import Path
import torch
from scale50_diagnostics import load_env
from trace_last_policy import load_actor

root = Path(__file__).resolve().parent
folder = next((root/'logs/kaggle/lowbattery_curriculum/p5').rglob('manifest.json')).parent
cfg = json.loads((folder/'manifest.json').read_text())['config']
cfg.update(replay_probability=0., max_steps=30000, initial_battery=(100.,100.))
ns = load_env((folder/'source_snapshot.py').read_text())
env = ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**cfg))
torch.set_num_threads(1)
predict = load_actor(folder/'last_model.zip')
obs, _ = env.reset(seed=2026)
visits, actions = Counter(), Counter()
blocked = away = last_clean = 0
rows = []
for step in range(1,30001):
    action, probs = predict(obs)
    visits[env.pos] += 1
    actions[env.ACTIONS[action]] += 1
    away += int(action == 5 and env.pos != env.dock)
    obs, reward, _, _, info = env.step(action)
    blocked += int(info['blocked'])
    if info['dirt_removed']: last_clean = step
    if step % 1000 == 0:
        rows.append(dict(step=step,dirt=float(sum(env.dirt.values())),battery=env.battery,
                         pos=env.pos,actions=dict(actions),blocked=blocked,away_charge=away,
                         depletions=env.depletions,last_clean=last_clean,unique_cells=len(visits),
                         remaining=[dict(pos=p,dirt=float(d),visits=visits[p]) for p,d in env.dirt.items() if d>0]))
out = root/'reports/lowbattery_curriculum/p5_30k_trajectory.json'
out.write_text(json.dumps(dict(config=cfg,checkpoints=rows),indent=2))
print(json.dumps([{k:v for k,v in r.items() if k!='remaining'} for r in rows if r['step']%5000==0],indent=2))
