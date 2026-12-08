import copy,json
import numpy as np
from audit_reward_signal_50 import restore,states,forward,out
start=restore(states[-1]);p,v=forward(start._obs());rows=[]
for a in (1,3,6):
 immediate=copy.deepcopy(start);obs,r,_,_,_=immediate.step(a);td=.01*r+.995*forward(obs)[1]-v;returns=[]
 for seed in range(12):
  e=copy.deepcopy(immediate);rng=np.random.default_rng(2000+seed);total=.01*r
  for t in range(1,1000):
   probs,_=forward(e._obs());act=int(rng.choice(7,p=probs/probs.sum()));_,rew,_,_,_=e.step(act);total+=.995**t*.01*rew
  total+=.995**1000*forward(e._obs())[1];returns.append(total)
 rows.append(dict(action=start.ACTIONS[a],probability=float(p[a]),one_step_td=td,mean_sampled_Q=float(np.mean(returns)),se=float(np.std(returns,ddof=1)/np.sqrt(len(returns))),returns=returns))
pair=np.array(rows[0]['returns'])-np.array(rows[1]['returns'])
result=dict(state_step=9000,rows=rows,paired_S_minus_W_mean=float(pair.mean()),paired_S_minus_W_se=float(pair.std(ddof=1)/np.sqrt(len(pair))),bootstrap_weight=.995**1000,limitations='12 common sampling seeds; forced first action only followed by unchanged sampled policy. This does not estimate the full oracle-route advantage and should not be treated as a reliable ranking if uncertainty overlaps zero.')
(out/'action_credit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
