"""Frozen-policy trace and evidence summary for the 50x50 horizon pilot."""
import ast
import argparse
import collections
import dataclasses
import json
from pathlib import Path
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from trace_last_policy import load_actor

ROOT = Path(__file__).resolve().parent

def load_env(source):
    tree = ast.parse(source)
    tree.body = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in ('TaskConfig', 'StandaloneCleaningRobotEnv', 'ArrayDirt')]
    ns = dict(dataclass=dataclasses.dataclass, np=np, gym=gym, spaces=spaces, deque=collections.deque)
    exec(compile(tree, 'saved_env', 'exec'), ns)
    return ns

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--steps', type=int, default=10000)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    folder = next((args.run_dir or ROOT/'logs/kaggle/stage1_scale_followup/s1-50x50-a20-h6000-d1p0-s0-10m').rglob('manifest.json')).parent
    cfg = json.loads((folder/'manifest.json').read_text())['config']
    ns = load_env((folder/'source_snapshot.py').read_text())
    cfg['max_steps'] = args.steps
    env = ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**cfg))
    obs, _ = env.reset(seed=2026)
    predict = load_actor(folder/'last_model.zip')
    visits = collections.Counter()
    checkpoints, events = [], []
    actions = collections.Counter()
    last_clean = 0
    for step in range(1,args.steps+1):
        a, _ = predict(obs)
        before = dict(pos=env.pos,battery=env.battery,current_dirt=env.dirt.get(env.pos,0))
        visits[env.pos] += 1
        actions[env.ACTIONS[a]] += 1
        obs, reward, _, _, info = env.step(a)
        if info['dirt_removed']:
            last_clean = step
        if a == 5 or (info['battery_depleted'] and len(events)<30):
            events.append(dict(step=step,action=env.ACTIONS[a],**before,depleted=info['battery_depleted']))
        if step % 1000 == 0:
            checkpoints.append(dict(step=step,dirt=sum(env.dirt.values()),battery=env.battery,
                depletions=env.depletions,last_clean=last_clean,visited=len(visits),actions=dict(actions),
                remaining=[dict(pos=p,dirt=d,visits=visits[p]) for p,d in env.dirt.items() if d>0]))
    result=dict(checkpoints=checkpoints,events=events[:100],most_visited=visits.most_common(10))
    (args.output or ROOT/'reports/stage1_scale_followup/h6000_trajectory.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({**result,'checkpoints':[{k:v for k,v in x.items() if k!='remaining'} for x in checkpoints]}))

if __name__ == '__main__':
    main()
