"""One-factor cost and exploration pilots; same seed, last model and checkpoints."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
source=(ROOT/'kaggle/s1-50x50-stability-lr5e5-s0-10m/train.py').read_text()
compile(source,'cost_exploration','exec')
variants=[('move001',{'move_cost':.001},.01),('entropy015',{},.015),
          ('entropy020',{},.02),('relocation120',{'relocation_cost':120.},.01),
          ('charge10',{'charge_gain':[10.,10.]},.01)]
jobs=[]
for grid in (50,7):
    base=(json.loads((ROOT/'kaggle/s1-50x50-np-entropy001-s0/task.json').read_text()) if grid==50 else
          json.loads((ROOT/'logs/final_runs/latest/static_7x7/seed_0/manifest.json').read_text())['config'])
    for variant,change,entropy in variants:
        cfg=dict(base,low_battery_multiplier=1.,low_battery_threshold=.2,**change)
        slug=f's1-{grid}x{grid}-costexp-{variant}-s0-10m'
        owner='chevin77' if grid==50 else 'moochy'
        args=['--grid',str(grid),'--seed','0','--horizon',str(cfg['max_steps']),'--timesteps','10000000',
              '--config','/kaggle/working/task.json','--reward-scale','0.01','--gae-lambda','0.995',
              '--gamma','0.995','--rollout-steps','256','--ent-coef','0.03','--final-ent-coef',str(entropy),
              '--learning-rate','0.0001','--final-learning-rate','0.000001','--clip-range','0.1',
              '--eval-freq','1000000' if grid==50 else '50000','--checkpoint-freq','1000000',
              '--n-envs','8','--threads','1','--run-name',slug,'--output-root','/kaggle/working/scale_costexp']
        folder=ROOT/'kaggle'/slug;folder.mkdir(exist_ok=False)
        code="import subprocess,sys\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
        code+=f"Path('/kaggle/working/train.py').write_text({source!r})\nPath('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
        nb=dict(cells=[dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(True))],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5)
        meta=dict(id=f'{owner}/{slug}',title=slug,code_file='run.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=True,dataset_sources=[],competition_sources=[],kernel_sources=[])
        for name,obj in [('run.ipynb',nb),('task.json',cfg),('kernel-metadata.json',meta),('launch_args.json',args)]:
            (folder/name).write_text(json.dumps(obj,indent=2))
        (folder/'train.py').write_text(source)
        jobs.append(dict(id=meta['id'],grid=grid,variant=variant,seed=0,budget=10000000,horizon=cfg['max_steps'],config_change=change,final_entropy=entropy))
out=ROOT/'reports/scale_costexp';out.mkdir(exist_ok=True)
(out/'batch.json').write_text(json.dumps(jobs,indent=2))
print(json.dumps(jobs,indent=2))
