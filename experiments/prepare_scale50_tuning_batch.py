"""Nine one-seed scale pilots, each changing one factor from the H6000 control."""
import json
from pathlib import Path
from optimize_scale_environment import optimize

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'kaggle/s1-50x50-a20-h6000-d1p0-s0-10m'
source=optimize((BASE/'train.py').read_text())
assert source.count('n_steps=256, batch_size=256')==1
assert source.count('gamma=.995, gae_lambda=args.gae_lambda')==1
source=source.replace('n_steps=256, batch_size=256','n_steps=args.rollout_steps, batch_size=256')
source=source.replace('gamma=.995, gae_lambda=args.gae_lambda','gamma=args.gamma, gae_lambda=args.gae_lambda')
source=source.replace("    p.add_argument('--n-envs'", "    p.add_argument('--gamma', type=float, default=.995)\n    p.add_argument('--rollout-steps', type=int, default=256)\n    p.add_argument('--n-envs'",1)
source=source.replace("    if not np.isfinite(args.reward_scale)","    if not 0 < args.gamma < 1 or args.rollout_steps < 1:\n        p.error('invalid gamma or rollout steps')\n    if not np.isfinite(args.reward_scale)",1)
source=source.replace('planned_training_seeds=list(range(10))','planned_training_seeds=[args.seed]')
source=source.replace("manifest = dict(schema_version=4", "manifest = dict(environment_implementation='numpy_static_equivalent_v1', schema_version=4",1)
compile(source,'scale50_numpy','exec')
base=json.loads((BASE/'task.json').read_text())
jobs=[
    dict(tag='control',reason='Implementation control: same configuration as prior best pilot'),
    dict(tag='h7000',horizon=7000,reason='More route time, below observed depletion step'),
    dict(tag='h8000',horizon=8000,reason='Expose battery depletion and charging within training episode'),
    dict(tag='budget20m',budget=20000000,reason='More training with unchanged horizon; schedules span full budget'),
    dict(tag='energyhalf',energy=.5,reason='Diagnostic: reduce baseline energy to separate energy limit from route coverage'),
    dict(tag='energy150',energy=1.5,reason='Expose recharge need sooner through baseline energy, not low-battery multiplier'),
    dict(tag='gamma0999',gamma=.999,reason='Longer discounted credit assignment'),
    dict(tag='entropy001',final_entropy=.01,reason='Retain more exploration late in training'),
    dict(tag='rollout1024',rollout=1024,reason='Longer rollout segments; total rollout becomes 8192 transitions'),
]
records=[]
for i,job in enumerate(jobs):
    owner='chevin77' if i<4 else 'moochy'
    slug=f's1-50x50-np-{job["tag"]}-s0'
    cfg=dict(base,max_steps=job.get('horizon',6000),low_battery_multiplier=1.0)
    for kind in ('move','clean','stay'):
        cfg[kind+'_energy']=[x*job.get('energy',1.) for x in base[kind+'_energy']]
    budget=job.get('budget',10000000)
    args=['--grid','50','--seed','0','--horizon',str(cfg['max_steps']),'--timesteps',str(budget),
          '--config','/kaggle/working/task.json','--reward-scale','0.01','--gae-lambda','0.995',
          '--gamma',str(job.get('gamma',.995)),'--rollout-steps',str(job.get('rollout',256)),
          '--ent-coef','0.03','--final-ent-coef',str(job.get('final_entropy',.003)),
          '--learning-rate','0.0001','--final-learning-rate','0.000001','--eval-freq','1000000',
          '--n-envs','8','--threads','1','--run-name',slug,'--output-root','/kaggle/working/scale50_tuning']
    folder=ROOT/'kaggle'/slug
    folder.mkdir(exist_ok=True)
    code="import subprocess,sys\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    code+=f"Path('/kaggle/working/train.py').write_text({source!r})\nPath('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
    nb=dict(cells=[dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(True))],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5)
    meta=dict(id=f'{owner}/{slug}',title=slug,code_file='run.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=True,dataset_sources=[],competition_sources=[],kernel_sources=[])
    for name,obj in [('run.ipynb',nb),('task.json',cfg),('kernel-metadata.json',meta),('launch_args.json',args)]:
        (folder/name).write_text(json.dumps(obj,indent=2))
    (folder/'train.py').write_text(source)
    records.append(dict(job,id=meta['id'],seed=0,stage=1,grid=50,horizon=cfg['max_steps'],budget=budget,
                        low_battery_multiplier=1.))
out=ROOT/'reports/scale50_tuning';out.mkdir(exist_ok=True)
(out/'batch.json').write_text(json.dumps(records,indent=2))
baseline=json.loads((ROOT/'logs/final_runs/latest/dynamic_7x7/seed_0/manifest.json').read_text())['config']
large=json.loads((ROOT/'kaggle/s2-50x50-discharge1p0-s0-10m/task.json').read_text())
diff={k:dict(baseline=baseline.get(k),scale50=large.get(k)) for k in sorted(baseline.keys()|large.keys()) if baseline.get(k)!=large.get(k)}
(out/'stage2_config_audit.json').write_text(json.dumps(diff,indent=2))
print(json.dumps(records,indent=2))
