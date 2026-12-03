import csv, json, hashlib, importlib.util, sys
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
import argparse
parser=argparse.ArgumentParser(description='Posthoc analysis of a trusted Stage 1 run; does not retrain or modify weights.')
parser.add_argument('run_dir', type=Path)
root=parser.parse_args().run_dir
manifest=json.loads((root/'manifest.json').read_text())
assert hashlib.sha256((root/'source_snapshot.py').read_bytes()).hexdigest()==manifest['source_sha256']
spec=importlib.util.spec_from_file_location('stage1_downloaded',root/'source_snapshot.py')
module=importlib.util.module_from_spec(spec); sys.modules[spec.name]=module; spec.loader.exec_module(module)
config=module.TaskConfig(**manifest['config'])
torch.set_num_threads(1)
# Replace serialized Python 3.13 schedules when loading on Python 3.11; weights unchanged.
model=PPO.load(root/'last_model.zip',device='cpu', custom_objects={'learning_rate':1e-5, 'lr_schedule':lambda _:1e-5, 'clip_range':.1})
probe=module.StandaloneCleaningRobotEnv(config)
initial_obs,_=probe.reset(seed=config.map_seed)
initial_map={str(k):v for k,v in probe.dirt.items()}
probe.dirt=dict.fromkeys(probe.dirt,0)
dock_observation_alias=bool(np.array_equal(initial_obs,probe._obs()))
probe.close()
analysis=root/'analysis'; analysis.mkdir(exist_ok=True)
metrics={}
for deterministic in [True,False]:
 m,rows=module.evaluate_model(model,config,list(range(100)) if not deterministic else [2026],deterministic=deterministic)
 m['mean_action_counts']={a:float(np.mean([r[a] for r in rows])) for a in module.StandaloneCleaningRobotEnv.ACTIONS}
 m['mean_invalid_actions']=float(np.mean([r['invalid_actions'] for r in rows]))
 m['reward_std']=float(np.std([r['reward'] for r in rows]))
 mode='argmax' if deterministic else 'sampled'
 metrics[mode]=m
 module.save_rows(analysis/f'posthoc_{mode}_episodes.csv',rows)
trace=[]; env=module.StandaloneCleaningRobotEnv(config); obs,_=env.reset(seed=2026)
for step in range(config.max_steps):
 with torch.no_grad():
  tensor,_=model.policy.obs_to_tensor(obs)
  probs=model.policy.get_distribution(tensor).distribution.probs.cpu().numpy()[0]
  value=float(model.policy.predict_values(tensor).item())
 a=int(np.argmax(probs)); pos=env.pos; battery=env.battery
 obs,reward,term,trunc,info=env.step(a)
 trace.append(dict(step=step+1,row=pos[0],col=pos[1],battery=battery,action=env.ACTIONS[a],reward=reward,dirt_remaining=info['total_dirt'],critic_value=value,**{f'p_{name}':float(probs[i]) for i,name in enumerate(env.ACTIONS)}))
module.save_rows(analysis/'last_argmax_trace.csv',trace)
rows=list(csv.DictReader((root/'learning_curve.csv').open()))
steps=np.array([int(r['timesteps']) for r in rows]); reward=np.array([float(r['total_reward']) for r in rows]); means=np.array([float(r['mean_reward']) for r in rows])
windows=[]
last_step=int(steps.max())
window_bounds=[(0,min(100000,last_step))]
if last_step>100000:
 window_bounds.append((100000,min(400000,last_step)))
for start in range(400000,last_step,400000):
 window_bounds.append((start,min(start+400000,last_step)))
for start,end in window_bounds:
 values=reward[(steps>start)&(steps<=end)]
 windows.append(dict(start=start,end=end,episodes=len(values),mean=float(values.mean()),std=float(values.std()),min=float(values.min()),max=float(values.max())))
summary=dict(source_hash_verified=True,model_sha256=hashlib.sha256((root/'last_model.zip').read_bytes()).hexdigest(),local_versions=dict(torch=torch.__version__,numpy=np.__version__),load_note='Python-version-specific serialized optimizer schedules replaced for inference only. Weights unchanged; local versions differ from Kaggle. Argmax return and final dirt match recorded Kaggle evaluation.',dock_observation_alias=dock_observation_alias,initial_dirt_map=initial_map,evaluation_note='Posthoc local evaluation on same fixed map. Sampled 100 episodes measure action sampling variability, not map generalization or training-seed robustness.',evaluation=metrics,training_windows=windows,largest_training_episode_drop=dict(timestep=int(steps[np.argmin(np.diff(reward))+1]),change=float(np.diff(reward).min())),last_100_mean=float(reward[-100:].mean()),last_100_std=float(reward[-100:].std()),network=str(model.policy),trace_samples=[trace[i] for i in [0,7,8,9,100,499]])
module.write_json(analysis/'analysis.json',summary)
print(json.dumps({k:v for k,v in summary.items() if k not in ('network','trace_samples')},indent=2))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, axes=plt.subplots(2,1,figsize=(11,7),constrained_layout=True)
for ax, threshold, title in [(axes[0],0,'Full training (early penalties retained)'),
                             (axes[1],100000,'Detail after 100,000 transitions (early training omitted)')]:
    mask=steps>=threshold
    ax.plot(steps[mask],reward[mask],color='#87a8c9',alpha=.5,lw=.7,label='Total reward per training episode')
    ax.plot(steps[mask],means[mask],color='#be6200',lw=1.6,label='Mean of last 100 completed episodes')
    ax.set(title=title,xlabel='Training transitions',ylabel='Undiscounted episode reward')
    ax.grid(alpha=.2)
    ax.legend(loc='lower right')
fig.suptitle(
    f'Stage 1 {config.grid_size}x{config.grid_size} | seed {manifest["arguments"]["seed"]} | '
    f'fixed map {config.map_seed} | horizon {config.max_steps}\n'
    'Sampled PPO training rewards; not deterministic evaluation success')
fig.savefig(analysis/'learning_curve_detail.png',dpi=160)
plt.close(fig)
