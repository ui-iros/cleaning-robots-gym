"""Read-only frozen-policy interventions; never updates or selects checkpoints."""
import copy
import io
import json
import zipfile
from collections import deque, Counter
import numpy as np
import torch
from scale50_diagnostics import ROOT, load_env
from trace_last_policy import load_actor

def path_to(env, targets):
    q=deque([(env.pos,[])])
    seen={env.pos}
    while q:
        p,path=q.popleft()
        if p in targets:return p,path
        for a,(dr,dc) in enumerate(env.DELTAS):
            v=(p[0]+dr,p[1]+dc)
            if env._valid(v) and v not in seen:
                seen.add(v);q.append((v,path+[a]))
    raise RuntimeError('unreachable')

def load(slug):
    p=next((ROOT/'logs/kaggle/scale50_tuning'/slug).rglob('manifest.json')).parent
    ns=load_env((p/'source_snapshot.py').read_text())
    cfg=json.loads((p/'manifest.json').read_text())['config']
    env=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**cfg))
    with zipfile.ZipFile(p/'last_model.zip') as z:
        state=torch.load(io.BytesIO(z.read('policy.pth')),map_location='cpu',weights_only=True)
    def value(obs):
        x=torch.as_tensor(obs,dtype=torch.float32).reshape(1,-1)
        with torch.no_grad():
            for i in (0,2):
                x=torch.tanh(torch.nn.functional.linear(x,state[f'mlp_extractor.value_net.{i}.weight'],state[f'mlp_extractor.value_net.{i}.bias']))
            return float(torch.nn.functional.linear(x,state['value_net.weight'],state['value_net.bias']).item())
    return env,load_actor(p/'last_model.zip'),value

def desc(e,predict):
    a,p=predict(e._obs())
    return dict(pos=e.pos,battery=e.battery,dirt=float(sum(e.dirt.values())),action=e.ACTIONS[a],
                probabilities={name:float(x) for name,x in zip(e.ACTIONS,p)})

def plan_return(env,plan,horizon=2000):
    e=copy.deepcopy(env);ret=0.;nclean=0
    for t in range(horizon):
        action=plan[t] if t<len(plan) else 6
        _,r,_,_,info=e.step(action)
        ret+=.995**t*r
        nclean+=info['dirt_removed']
    return dict(discounted_raw_return=ret,removed=float(nclean),depletions=e.depletions)

def main():
    torch.set_num_threads(1)
    env,predict,value=load('s1-50x50-np-entropy001-s0')
    obs,_=env.reset(seed=2026)
    visits=Counter();seen_dirt=set();first_stay=None;charges=[];depleted=None
    for step in range(1,18001):
        a,_=predict(obs)
        visits[env.pos]+=1
        for dr,dc in env.LOCAL_OFFSETS:
            p=env.pos[0]+dr,env.pos[1]+dc
            if env.dirt.get(p,0)>0:seen_dirt.add(p)
        if a==6 and first_stay is None:
            first_stay=copy.deepcopy(env);stay_step=step
        if a==5:charges.append(dict(step=step,pos=env.pos,battery=env.battery))
        obs,_,_,_,info=env.step(a)
        if info['battery_depleted']:
            depleted=dict(step=step,pos_after=env.pos,battery=env.battery);break
    s=first_stay
    targets={p for p,d in s.dirt.items() if d>0}
    target,path=path_to(s,targets)
    dock,dock_path=path_to(s,{s.dock})
    tests={}
    for battery in (0,1,5,7,10,20,50,100):
        e=copy.deepcopy(s);e.battery=battery
        tests[str(battery)]=desc(e,predict)
    dirt_probe={}
    for label,p in [('current',s.pos),('north',(s.pos[0]-1,s.pos[1])),('east',(s.pos[0],s.pos[1]+1))]:
        if p in s.dirt.index:
            e=copy.deepcopy(s);e.dirt[p]=1
            dirt_probe[label]=desc(e,predict)
    clean=int(np.ceil(s.dirt[target]/s.config.cleaning_amount[0]))
    route=path+[4]*clean
    q=[]
    for a in range(7):
        e=copy.deepcopy(s);o,r,_,_,info=e.step(a)
        q.append(dict(action=e.ACTIONS[a],raw_reward=r,critic_td_score=.01*r+.995*value(o),
                      parts=info['reward_parts']))
    # Same local observation, different remote dirt: unavoidable input aliasing.
    empty=copy.deepcopy(s)
    local={(s.pos[0]+dr,s.pos[1]+dc) for dr,dc in s.LOCAL_OFFSETS}
    for p in empty.cleanable_cells:
        if p not in local:empty.dirt[p]=0
    alias=dict(same_observation=bool(np.array_equal(s._obs(),empty._obs())),
               original_dirt=float(sum(s.dirt.values())),alternate_dirt=float(sum(empty.dirt.values())),
               original_value=value(s._obs()),alternate_value=value(empty._obs()))
    dock_probes=[]
    for battery in (0,5,20,50):
        e=copy.deepcopy(s);e.pos=e.dock;e.battery=battery
        dock_probes.append(desc(e,predict))
    result=dict(first_stay_step=stay_step,first_stay=desc(s,predict),nearest_dirty_cell=target,
       distance_to_dirt=len(path),route_actions=[s.ACTIONS[a] for a in route],distance_to_dock=len(dock_path),
       minimum_route_clean_energy=len(path)*s.config.move_energy[0]+clean*s.config.clean_energy[0],
       minimum_return_energy=len(dock_path)*s.config.move_energy[0],
       route_then_stay=plan_return(s,route),always_stay=plan_return(s,[]),
       battery_probes=tests,dirt_probes=dirt_probe,one_step_critic_scores=q,aliasing=alias,dock_probes=dock_probes,
       charges=charges[:10],charge_count=len(charges),first_depletion=depleted,
       remaining_cells=len(targets),remaining_previously_visible=len(targets&seen_dirt))
    # Frozen sampled policy is diagnostic only; argmax remains the evaluation standard.
    sampled=[]
    for seed in range(3):
        e,pr,_=load('s1-50x50-np-entropy001-s0');ob,_=e.reset(seed=2026)
        rng=np.random.default_rng(seed);counts=Counter()
        for t in range(10000):
            _,p=pr(ob);a=int(rng.choice(7,p=p/p.sum()))
            counts[e.ACTIONS[a]]+=1;ob,_,_,_,_=e.step(a)
        sampled.append(dict(policy_seed=seed,remaining=float(sum(e.dirt.values())),depletions=e.depletions,actions=dict(counts)))
    result['sampled_diagnostic']=sampled
    out=ROOT/'reports/scale50_tuning/deep_debug.json'
    out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
