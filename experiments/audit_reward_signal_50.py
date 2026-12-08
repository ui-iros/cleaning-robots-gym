"""Frozen-state reward/objective audit; no policy training or Kaggle changes."""
import copy,io,json,math,zipfile
from pathlib import Path
import numpy as np
import torch
from scale50_diagnostics import load_env
from debug_scale50_policy import path_to
root=Path(__file__).resolve().parent
out=root/'reports/reward_signal_audit';out.mkdir(exist_ok=True)
folder=next((root/'logs/kaggle/visit_splitlr').rglob('last_model.zip')).parent
ns=load_env((folder/'source_snapshot.py').read_text())
cfg=json.loads((folder/'manifest.json').read_text())['config'];cfg.update(replay_probability=0,max_steps=30000)
states=json.loads((root/'reports/checkpoint_routes_20261207/tail_states.json').read_text())
parent=next(folder.rglob('checkpoint_4001792.zip'))
with zipfile.ZipFile(parent) as z:w=torch.load(io.BytesIO(z.read('policy.pth')),map_location='cpu',weights_only=True)
torch.set_num_threads(1)
def forward(obs):
 x=torch.as_tensor(obs,dtype=torch.float32);ys=[]
 with torch.no_grad():
  for branch,head in [('policy_net','action_net'),('value_net','value_net')]:
   p='mlp_extractor.'+branch+'.'
   h=torch.tanh(torch.nn.functional.linear(x[:14],w[p+'0.old_weight'],w[p+'0.bias'])+torch.nn.functional.linear(x[14:],w[p+'0.new_weight']))
   h=torch.tanh(torch.nn.functional.linear(h,w[p+'2.weight'],w[p+'2.bias']))
   ys.append(torch.nn.functional.linear(h,w[head+'.weight'],w[head+'.bias']))
 return torch.softmax(ys[0],-1).numpy(),float(ys[1].item())
def restore(state):
 e=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**cfg));e.reset(seed=2026)
 e.pos=tuple(state['pos']);e.battery=state['battery'];e.visited={tuple(x) for x in state['visited']};e.dirt=ns['ArrayDirt']({tuple(p):d for p,d in state['dirt']});return e
def main():
 rows=[]
 for state in states:
  start=restore(state);target,route=path_to(start,{p for p,d in start.dirt.items() if d>0});route+=[4]*int(math.ceil(start.dirt[target]))
  for mode in ('stay','argmax','nearest_then_stay','all_nearest_then_stay'):
   e=copy.deepcopy(start);plan=list(route) if mode=='nearest_then_stay' else [];parts={};g=.995
   for t in range(2000):
    if mode=='all_nearest_then_stay' and not plan and sum(e.dirt.values())>0:
     cell,plan=path_to(e,{p for p,d in e.dirt.items() if d>0});plan+=[4]*int(math.ceil(e.dirt[cell]))
    a=plan.pop(0) if plan else (int(forward(e._obs())[0].argmax()) if mode=='argmax' else 6)
    _,r,_,_,info=e.step(a)
    assert abs(r-sum(info['reward_parts'].values()))<1e-9
    expected=-cfg['alpha_global']*sum(e.dirt.values())/(cfg['dmax']*len(e.cleanable_cells))
    assert abs(info['reward_parts']['global_cleanliness']-expected)<1e-9
    for k,v in info['reward_parts'].items():parts[k]=parts.get(k,0)+g**t*v
   rows.append(dict(start_step=state['step'],mode=mode,start_dirt=sum(start.dirt.values()),end_dirt=sum(e.dirt.values()),moves_to_nearest=len(route)-1,return_raw=sum(parts.values()),return_scaled=.01*sum(parts.values()),parts=parts,depletions=e.depletions))
 # Same observation, different distant dirt: test identifiability, not a training result.
 e=restore(states[-1]);other=copy.deepcopy(e);removed=[]
 for p,d in list(other.dirt.items()):
  if d>0 and max(abs(p[0]-e.pos[0]),abs(p[1]-e.pos[1]))>1:other.dirt[p]=0.;removed.append(p)
 alias=dict(same_observation=bool(np.array_equal(e._obs(),other._obs())),removed_remote_cells=removed,dirty_total=sum(e.dirt.values()),other_total=sum(other.dirt.values()),critic_dirty=forward(e._obs())[1],critic_other=forward(other._obs())[1])
 n=len(e.cleanable_cells);unit=cfg['alpha_global']/(cfg['dmax']*n)
 result=dict(config=cfg,cleanable_cells=n,global_penalty_per_unit=unit,scaled_global_penalty_per_unit=.01*unit,global_signal_ratio_7x7_to_50x50=n/43,discount_weight={str(t):.995**t for t in (100,200,500,1000)},single_known_dirt_max_travel_steps=math.log(cfg['move_cost']/(cfg['move_cost']+.005*(cfg['alpha_clean']/cfg['dmax']-cfg['clean_cost'])+unit))/math.log(.995),returns=rows,observation_alias=alias,limitations='Oracle routing uses privileged dirt map only to compare available returns; not autonomous success. Positive uniform reward scaling preserves ordering of true returns, but may change neural optimization.')
 (out/'reward_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
