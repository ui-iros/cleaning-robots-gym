"""One-factor PPO stability and seeded initial-state diversity pilots."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
source=(ROOT/'kaggle/s1-50x50-e001-b20-s0-10m/train.py').read_text()
source=source.replace("('move_energy','clean_energy','stay_energy','charge_gain','cleaning_amount','initial_battery')", "('move_energy','clean_energy','stay_energy','charge_gain','cleaning_amount')")
source=source.replace('        self.battery = float(c.initial_battery[0])', '''        self.battery = (float(c.initial_battery[0]) if c.initial_battery[0]==c.initial_battery[1]
                        else float(self.np_random.uniform(*c.initial_battery)))
        self.reset_battery = self.battery''',1)
source=source.replace("{'initial_dirt':self.initial_dirt}","{'initial_dirt':self.initial_dirt, 'initial_battery':self.reset_battery}")
source=source.replace('initial_battery=config.initial_battery[0],horizon=', 'initial_battery=env.reset_battery,horizon=')
source=source.replace('clip_range=.1, max_grad_norm=', 'clip_range=args.clip_range, max_grad_norm=',1)
source=source.replace("    p.add_argument('--gamma'", "    p.add_argument('--clip-range', type=float, default=.1)\n    p.add_argument('--gamma'",1)
source=source.replace('    if args.checkpoint_freq < 1:',"    if not 0 < args.clip_range < 1:\n        p.error('clip-range must be between 0 and 1')\n    if args.checkpoint_freq < 1:",1)
# Compare progress from identical full-battery start, even in randomized-start training.
source=source.replace('        self.config, self.out, self.freq = config, out, freq',
    "        self.config, self.out, self.freq = TaskConfig(**{**asdict(config), 'initial_battery':(100.,100.)}), out, freq",1)
source=source.replace("common_config = TaskConfig(**{**asdict(config), 'max_steps': 10000})",
    "common_config = TaskConfig(**{**asdict(config), 'max_steps': 10000, 'initial_battery':(100.,100.)})")
source=source.replace("transition='deterministic', initial_map='fixed',", "transition='deterministic given initial state', initial_map='fixed',\n                    initial_battery_distribution='seeded_uniform' if config.initial_battery[0]!=config.initial_battery[1] else 'fixed',\n                    callback_evaluation_initial_battery=100.,")
compile(source,'stability','exec')
jobs=[]
for grid in (50,7):
    base=(json.loads((ROOT/'kaggle/s1-50x50-np-entropy001-s0/task.json').read_text()) if grid==50 else
          json.loads((ROOT/'logs/final_runs/latest/static_7x7/seed_0/manifest.json').read_text())['config'])
    for variant in ('lr5e5','clip005','batteryuniform'):
        cfg=dict(base,low_battery_multiplier=1.,low_battery_threshold=.2)
        if variant=='batteryuniform':cfg['initial_battery']=[20.,100.]
        slug=f's1-{grid}x{grid}-stability-{variant}-s0-10m'
        owner='chevin77' if grid==50 else 'moochy'
        args=['--grid',str(grid),'--seed','0','--horizon',str(cfg['max_steps']),'--timesteps','10000000',
              '--config','/kaggle/working/task.json','--reward-scale','0.01','--gae-lambda','0.995',
              '--gamma','0.995','--rollout-steps','256','--ent-coef','0.03','--final-ent-coef','0.01',
              '--learning-rate','0.00005' if variant=='lr5e5' else '0.0001','--final-learning-rate','0.000001',
              '--clip-range','0.05' if variant=='clip005' else '0.1',
              '--eval-freq','1000000' if grid==50 else '50000','--checkpoint-freq','1000000',
              '--n-envs','8','--threads','1','--run-name',slug,'--output-root','/kaggle/working/scale_stability']
        folder=ROOT/'kaggle'/slug;folder.mkdir(exist_ok=False)
        code="import subprocess,sys\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
        code+=f"Path('/kaggle/working/train.py').write_text({source!r})\nPath('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
        nb=dict(cells=[dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(True))],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5)
        meta=dict(id=f'{owner}/{slug}',title=slug,code_file='run.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=True,dataset_sources=[],competition_sources=[],kernel_sources=[])
        for name,obj in [('run.ipynb',nb),('task.json',cfg),('kernel-metadata.json',meta),('launch_args.json',args)]:
            (folder/name).write_text(json.dumps(obj,indent=2))
        (folder/'train.py').write_text(source)
        jobs.append(dict(id=meta['id'],variant=variant,grid=grid,seed=0,budget=10000000,horizon=cfg['max_steps'],initial_battery=cfg['initial_battery'],learning_rate=5e-5 if variant=='lr5e5' else 1e-4,clip_range=.05 if variant=='clip005' else .1))
out=ROOT/'reports/scale_stability';out.mkdir(exist_ok=True)
(out/'batch.json').write_text(json.dumps(jobs,indent=2))
print(json.dumps(jobs,indent=2))
