"""Oracle routes for diagnosis only, evaluated with unmodified environment reward."""
import copy, json
from collections import deque, Counter
from pathlib import Path
import torch
from scale50_diagnostics import load_env
from trace_last_policy import load_actor
root=Path(__file__).resolve().parent
folder=next((root/'logs/kaggle/lowbattery_curriculum/p5').rglob('manifest.json')).parent
cfg=json.loads((folder/'manifest.json').read_text())['config']
cfg.update(replay_probability=0.,max_steps=40000,initial_battery=(100.,100.))
ns=load_env((folder/'source_snapshot.py').read_text())
env=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**cfg))
torch.set_num_threads(1)
predict=load_actor(folder/'last_model.zip')
env.reset(seed=2026)
for step in range(30000):
    a,_=predict(env._obs())
    if a==6:break
    env.step(a)
def route(e,targets):
    queue=deque([(e.pos,[])])
    seen={e.pos}
    while queue:
        p,path=queue.popleft()
        if p in targets:return path
        for a,(dr,dc) in enumerate(e.DELTAS):
            q=(p[0]+dr,p[1]+dc)
            if e._valid(q) and q not in seen:
                seen.add(q);queue.append((q,path+[a]))
    raise RuntimeError('Unreachable target')
results=[]
for mode in ('stay','dock_then_policy','nearest_dirt'):
    e=copy.deepcopy(env)
    pending=deque(route(e,{e.dock}) if mode=='dock_then_policy' else [])
    charged=mode!='dock_then_policy'
    total=discounted=0.
    counts=Counter();parts=Counter();first_zero=None
    for t in range(10000):
        if mode=='stay':a=6
        elif pending:a=pending.popleft()
        elif not charged:
            if e.battery<e.config.capacity:a=5
            else:charged=True;a=predict(e._obs())[0]
        elif mode=='dock_then_policy':a=predict(e._obs())[0]
        elif sum(e.dirt.values())==0:a=6
        elif e.dirt.get(e.pos,0)>0:a=4
        else:
            pending=deque(route(e,{p for p,d in e.dirt.items() if d>0}));a=pending.popleft()
        _,r,_,_,info=e.step(a)
        total+=r;discounted+=(.995**t)*r;counts[e.ACTIONS[a]]+=1
        for k,v in info['reward_parts'].items():parts[k]+=(.995**t)*v
        if first_zero is None and sum(e.dirt.values())==0:first_zero=t+1
    results.append(dict(mode=mode,total_reward=total,discounted_return=discounted,
        scaled_discounted_return=.01*discounted,reward_components=dict(parts),actions=dict(counts),
        final_dirt=float(sum(e.dirt.values())),battery=e.battery,depletions=e.depletions,first_zero=first_zero))
out=dict(start=dict(step=step+1,pos=env.pos,battery=env.battery,dirt=float(sum(env.dirt.values()))),gamma=.995,horizon=10000,results=results)
(root/'reports/lowbattery_curriculum/p5_return_comparison.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
