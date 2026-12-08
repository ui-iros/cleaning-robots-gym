"""Sampled-policy Monte Carlo check of critic at the failed five-dirt state."""
import copy,json
import numpy as np
from audit_reward_signal_50 import restore,states,forward,out
e=restore(states[-1]);obs=e._obs();p,v=forward(obs);returns=[];final=[]
for seed in range(16):
 env=copy.deepcopy(e);rng=np.random.default_rng(1000+seed);total=0.
 for j in range(2000):
  probs,_=forward(env._obs());a=int(rng.choice(7,p=probs/probs.sum()))
  _,r,_,_,_=env.step(a);total+=.995**j*.01*r
 total+=.995**2000*forward(env._obs())[1]
 returns.append(total);final.append(float(sum(env.dirt.values())))
result=dict(state_step=9000,start_dirt=float(sum(e.dirt.values())),critic=v,sampled_bootstrapped_return_mean=float(np.mean(returns)),standard_error=float(np.std(returns,ddof=1)/4),sample_count=16,horizon=2000,bootstrap_weight=.995**2000,returns=returns,final_dirt=final,limitations='One fixed diagnostic state, 16 independent sampling seeds; terminal tail uses the same critic with a very small discount weight. Not an all-state calibration claim.')
(out/'critic_mc.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
