"""One-factor frozen-policy diagnostics, with coordinate-fixed initial dirt."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from trace_last_policy import load_source,load_actor

torch.set_num_threads(1)
root=Path(__file__).resolve().parent
out=root/'reports/robustness_separate_7x7';out.mkdir(parents=True,exist_ok=True)
layouts=json.loads((root/'reports/robustness_combined_7x7/layouts.json').read_text())
cells=[(r,c) for r in range(1,8) for c in range(1,8)]
for layout in layouts:
 rng=np.random.default_rng(94000+layout['id'])
 while True:
  obstacles={cells[1:][i] for i in rng.choice(48,5,replace=False)}
  seen={(1,1)};stack=[(1,1)]
  while stack:
   r,c=stack.pop()
   for p in [(r-1,c),(r+1,c),(r,c-1),(r,c+1)]:
    if p in cells and p not in obstacles and p not in seen: seen.add(p);stack.append(p)
  if len(seen)==44:break
 layout['obstacles']=sorted(obstacles)
(out/'layouts.json').write_text(json.dumps(layouts,indent=2))
rows=[]
for mf in sorted((root/'logs/kaggle/stage2_7x7_gae0995').rglob('manifest.json')):
 folder=mf.parent;manifest=json.loads(mf.read_text());seed=manifest['arguments']['seed']
 mod=load_source(folder/'source_snapshot.py');predict=load_actor(folder/'last_model.zip')
 baseline=mod.StandaloneCleaningRobotEnv(mod.TaskConfig(**manifest['config']))
 baseline.reset(seed=1000000)
 original=dict(baseline.dirt); old_obstacles=set(baseline.obstacles)
 # Existing cleanable cells retain exactly their original dirt. Newly exposed
 # cells use a fixed auxiliary field; the former dock starts clean.
 aux=np.random.default_rng(93000)
 field={p:original.get(p,int(aux.choice(4,p=baseline.config.initial_dirt_probs))) for p in baseline.cells}
 field[baseline.dock]=0
 for group in ('baseline','dirt_only','dock_only','obstacles_only'):
  cases=[layouts[0]] if group=='baseline' else layouts
  for layout in cases:
   for episode in range(20):
    cfg=dict(manifest['config']);cfg['max_steps']=500
    if group=='dirt_only':cfg['map_seed']=layout['map_seed']
    env=mod.StandaloneCleaningRobotEnv(mod.TaskConfig(**cfg))
    if group=='dock_only':env.dock=tuple(layout['dock'])
    if group=='obstacles_only':env.obstacles=set(map(tuple,layout['obstacles']))
    # Generated combined obstacles must also permit the original dock.
    if env.dock in env.obstacles: raise ValueError('Dock overlaps obstacle')
    env.cleanable_cells=[p for p in env.cells if p!=env.dock and p not in env.obstacles]
    seen={env.dock};stack=[env.dock]
    while stack:
     r,c=stack.pop()
     for p in [(r-1,c),(r+1,c),(r,c-1),(r,c+1)]:
      if env._valid(p) and p not in seen:seen.add(p);stack.append(p)
    assert len(seen)==len(env.cleanable_cells)+1
    obs,_=env.reset(seed=82000+episode)
    if group in ('dock_only','obstacles_only'):
     env.dirt={p:field[p] for p in env.cleanable_cells};env.initial_dirt=sum(env.dirt.values());obs=env._obs()
    row=dict(training_seed=seed,group=group,layout=layout['id'],episode=episode,initial_dirt=env.initial_dirt,normalized_dirt=0.,near_clean=0.,depletions=0,blocked=0,away_charge=0,charge_old_dock=0,stay=0)
    visited=set()
    for _ in range(500):
     a,_=predict(obs);pos=tuple(env.pos);visited.add(pos)
     row['away_charge']+=int(a==5 and pos!=env.dock);row['charge_old_dock']+=int(a==5 and pos==(1,1) and pos!=env.dock)
     obs,_,_,_,info=env.step(a)
     row['normalized_dirt']+=info['normalized_dirt']/500;row['near_clean']+=info['near_clean_cell_fraction']/500
     row['depletions']+=int(info['battery_depleted']);row['blocked']+=int(info['blocked']);row['stay']+=int(a==6)
    row['final_dirt']=sum(env.dirt.values());row['coverage']=len(visited.intersection(env.cleanable_cells))/len(env.cleanable_cells)
    rows.append(row)
   print(seed,group,layout['id'],'complete',flush=True)
  with (out/'episodes.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
summary={}
for group in ('baseline','dirt_only','dock_only','obstacles_only'):
 rs=[r for r in rows if r['group']==group]
 summary[group]={k:float(np.mean([r[k] for r in rs])) for k in ('normalized_dirt','near_clean','final_dirt','coverage','depletions','blocked','away_charge','charge_old_dock')}
 summary[group].update(episodes=len(rs),depletion_free_fraction=float(np.mean([r['depletions']==0 for r in rs])))
(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
