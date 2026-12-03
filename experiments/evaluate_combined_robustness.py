"""Frozen-policy combined dock/obstacle/initial-dirt screening on 7x7."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from trace_last_policy import load_source, load_actor

torch.set_num_threads(1)
root=Path(__file__).resolve().parent
out=root/'reports/robustness_combined_7x7'
out.mkdir(parents=True,exist_ok=True)
cells=[(r,c) for r in range(1,8) for c in range(1,8)]
layouts=[]
for i,dock in enumerate([(1,7),(7,1),(7,7),(1,4),(4,4)]):
 rng=np.random.default_rng(62000+i)
 while True:
  candidates=[p for p in cells if p!=dock]
  obstacles={candidates[j] for j in rng.choice(len(candidates),5,replace=False)}
  seen={dock}; stack=[dock]
  while stack:
   r,c=stack.pop()
   for p in [(r-1,c),(r+1,c),(r,c-1),(r,c+1)]:
    if p in cells and p not in obstacles and p not in seen: seen.add(p);stack.append(p)
  if len(seen)==44: break
 layouts.append(dict(id=i,dock=dock,obstacles=sorted(obstacles),map_seed=72000+i))
(out/'layouts.json').write_text(json.dumps(layouts,indent=2))
rows=[]
for mf in sorted((root/'logs/kaggle/stage2_7x7_gae0995').rglob('manifest.json')):
 folder=mf.parent; manifest=json.loads(mf.read_text()); seed=manifest['arguments']['seed']
 module=load_source(folder/'source_snapshot.py'); predict=load_actor(folder/'last_model.zip')
 # Reproduce one original episode before applying any layout changes.
 baseline=module.StandaloneCleaningRobotEnv(module.TaskConfig(**manifest['config']))
 obs,_=baseline.reset(seed=1000000)
 for _ in range(500): obs,_,_,_,_=baseline.step(predict(obs)[0])
 with (folder/'final_argmax_eval.csv').open() as f: expected=next(csv.DictReader(f))
 assert abs(sum(baseline.dirt.values())-float(expected['final_dirt']))<1e-6, 'Baseline replay mismatch'
 for layout in layouts:
  for episode in range(20):
   cfg=dict(manifest['config']);cfg['map_seed']=layout['map_seed'];cfg['max_steps']=500
   env=module.StandaloneCleaningRobotEnv(module.TaskConfig(**cfg))
   env.dock=tuple(layout['dock']);env.obstacles=set(map(tuple,layout['obstacles']))
   env.cleanable_cells=[p for p in env.cells if p!=env.dock and p not in env.obstacles]
   obs,_=env.reset(seed=82000+episode)
   row=dict(training_seed=seed,layout=layout['id'],episode=episode,initial_dirt=env.initial_dirt,
            normalized_dirt=0.,near_clean=0.,depletions=0,blocked=0,away_charge=0,reward=0.,stay=0)
   visited=set()
   for _ in range(500):
    a,_=predict(obs);visited.add(tuple(env.pos));obs,r,_,_,info=env.step(a)
    row['normalized_dirt']+=info['normalized_dirt']/500
    row['near_clean']+=info['near_clean_cell_fraction']/500
    row['depletions']+=int(info['battery_depleted']);row['blocked']+=int(info['blocked'])
    row['away_charge']+=int(a==5 and tuple(env.pos)!=env.dock)
    row['stay']+=int(a==6);row['reward']+=r
   row['final_dirt']=sum(env.dirt.values());row['coverage']=len(visited.intersection(env.cleanable_cells))/len(env.cleanable_cells)
   rows.append(row)
  print('completed seed',seed,'layout',layout['id'],flush=True)
 with (out/'episodes.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
summary={}
for k in ['normalized_dirt','near_clean','final_dirt','coverage','depletions','blocked','away_charge','stay']:
 summary[k]=float(np.mean([r[k] for r in rows]))
summary.update(episodes=len(rows),depletion_free_fraction=float(np.mean([r['depletions']==0 for r in rows])))
(out/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2),flush=True)
