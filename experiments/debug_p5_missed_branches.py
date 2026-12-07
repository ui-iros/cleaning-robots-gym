"""Counterfactual branches at closest encounters with final missed dirt.

Forced actions use full-map knowledge for diagnosis, never policy evaluation.
Critic bootstrap is a heuristic, not a true counterfactual value target.
"""
import copy
import io
import json
import zipfile
from pathlib import Path
import numpy as np
import torch

setup = Path(__file__).with_name('debug_p5_returns.py').read_text().split('results=[]')[0]
exec(compile(setup, 'diagnostic_setup', 'exec'))
targets = {p for p, d in env.dirt.items() if d > 0}
with zipfile.ZipFile(folder / 'last_model.zip') as z:
    weights = torch.load(io.BytesIO(z.read('policy.pth')), map_location='cpu', weights_only=True)

def value(obs):
    x = torch.as_tensor(obs, dtype=torch.float32)
    with torch.no_grad():
        for layer in (0, 2):
            x = torch.tanh(torch.nn.functional.linear(x, weights[f'mlp_extractor.value_net.{layer}.weight'], weights[f'mlp_extractor.value_net.{layer}.bias']))
        return float(torch.nn.functional.linear(x, weights['value_net.weight'], weights['value_net.bias']).item())

# Keep earliest closest encounter for each missed cell.
env.reset(seed=2026)
closest = {}
for t in range(16000):
    for p in targets if env.dirt.get(env.pos, 0) == 0 else ():
        distance = abs(p[0]-env.pos[0])+abs(p[1]-env.pos[1])
        if p not in closest or distance < closest[p][0]:
            closest[p] = (distance, t, copy.deepcopy(env))
    env.step(predict(env._obs())[0])

def continuation(start, prefix, steps=2000):
    e = copy.deepcopy(start)
    g = 0.
    for t in range(steps):
        a = prefix[t] if t < len(prefix) else predict(e._obs())[0]
        _, r, _, _, _ = e.step(a)
        g += .995**t * .01 * r
    return dict(return_scaled=g, final_dirt=float(sum(e.dirt.values())),
                depletions=e.depletions, battery=e.battery)

rows = []
for target, (distance, t, start) in sorted(closest.items()):
    greedy, probs = predict(start._obs())
    branches = []
    for a in range(7):
        e = copy.deepcopy(start)
        _, r, _, _, _ = e.step(a)
        branches.append(dict(action=start.ACTIONS[a], probability=float(probs[a]),
            one_step_bootstrap=.01*r+.995*value(e._obs()),
            **continuation(start, [a])))
    prefix = route(start, {target}) + [4]*int(start.dirt[target])
    row = dict(target=target, distance=distance, step=t+1, pos=start.pos,
               battery=start.battery, dirt=float(sum(start.dirt.values())), observation=start._obs().tolist(),
               greedy=start.ACTIONS[greedy], critic=value(start._obs()),
               branches=branches, forced_route_actions=[start.ACTIONS[a] for a in prefix],
               forced_route_then_policy=continuation(start, prefix))
    rows.append(row)
    print(json.dumps({k:v for k,v in row.items() if k!='branches'}), flush=True)
out = root/'reports/lowbattery_curriculum/p5_missed_branches.json'
out.write_text(json.dumps(dict(horizon=2000,gamma=.995,reward_scale=.01,
    note='Earliest closest encounters; forced routes are diagnostic only; continuation is greedy, not sampled on-policy critic target.', rows=rows), indent=2))
