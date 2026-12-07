import json, os, time, platform
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
import original, optimized

def main():
    torch.set_num_threads(1)
    cfg=json.loads(Path('task.json').read_text())
    results=[]
    out=dict(cpu_count=os.cpu_count(),platform=platform.platform(),results=results,
             note='Throughput diagnostic only; no model selected. Dynamic RNG ordering differs.')
    for name,module in [('original',original),('numpy',optimized)]:
        for mode,n in [('dummy',8),('subproc',2),('subproc',4),('subproc',8)]:
            make=lambda: module.StandaloneCleaningRobotEnv(module.TaskConfig(**cfg))
            t=time.perf_counter()
            env=DummyVecEnv([make]*n) if mode=='dummy' else SubprocVecEnv([make]*n,start_method='fork')
            env.seed(0);env.reset()
            startup=time.perf_counter()-t
            t=time.perf_counter()
            for _ in range(4096//n):env.step(np.full(n,6,dtype=np.int64))
            seconds=time.perf_counter()-t
            row=dict(implementation=name,mode=mode,n_envs=n,startup_seconds=startup,
                     env_transitions_per_second=4096/seconds)
            if name=='numpy':
                # Equal 2048-transition rollout; timings only, not a learning comparison.
                model=PPO('MlpPolicy',env,n_steps=2048//n,batch_size=64,n_epochs=10,
                          policy_kwargs=dict(net_arch=dict(pi=[128,128],vf=[128,128])),
                          device='cpu',verbose=0,seed=0)
                t=time.perf_counter();model.learn(total_timesteps=4096)
                row['ppo_transitions_per_second']=4096/(time.perf_counter()-t)
                model.save(f'smoke_{mode}_{n}')
                loaded=PPO.load(f'smoke_{mode}_{n}',device='cpu')
                obs=env.reset()
                assert np.array_equal(model.predict(obs,deterministic=True)[0],loaded.predict(obs,deterministic=True)[0])
                row['model_save_reload']='pass'
            env.close()
            results.append(row)
            Path('benchmark.json').write_text(json.dumps(out,indent=2))
            print(json.dumps(row),flush=True)

if __name__=='__main__':main()
