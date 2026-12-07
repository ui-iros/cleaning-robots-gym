"""One-seed return-to-dock configuration pilots for the 50x50 case."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
source=(ROOT/'kaggle/s1-50x50-credit-creditlong-s0-10m/train.py').read_text()
base=json.loads((ROOT/'kaggle/s1-50x50-np-entropy001-s0/task.json').read_text())
variants=[
 ('charge20',{'charge_gain':[20.,20.]}),
 ('battery_uniform',{'initial_battery':[20.,100.]}),
 ('lowbattery_50',{'low_battery_threshold':.5}),
]
jobs=[]
for variant,change in variants:
 cfg=dict(base,**change)
 slug=f's1-50x50-return-{variant}-s0-10m'; owner='chevin77'
 args=['--grid','50','--seed','0','--horizon',str(cfg['max_steps']),'--timesteps','10000000',
       '--config','/kaggle/working/task.json','--reward-scale','.01','--gae-lambda','.999','--gamma','.999',
       '--rollout-steps','1024','--ent-coef','.03','--final-ent-coef','.01','--learning-rate','.0001',
       '--final-learning-rate','.000001','--clip-range','.1','--eval-freq','1000000','--checkpoint-freq','1000000',
       '--n-envs','8','--threads','1','--run-name',slug,'--output-root','/kaggle/working/return_dock']
 folder=ROOT/'kaggle'/slug; folder.mkdir(exist_ok=False)
 code="import subprocess,sys\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
 code+=f"Path('/kaggle/working/train.py').write_text({source!r})\nPath('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
 nb=dict(cells=[dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(True))],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5)
 meta=dict(id=f'{owner}/{slug}',title=slug,code_file='run.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=True,dataset_sources=[],competition_sources=[],kernel_sources=[])
 for name,obj in [('run.ipynb',nb),('task.json',cfg),('kernel-metadata.json',meta),('launch_args.json',args)]: (folder/name).write_text(json.dumps(obj,indent=2))
 (folder/'train.py').write_text(source)
 jobs.append(dict(id=meta['id'],variant=variant,grid=50,seed=0,budget=10000000,horizon=cfg['max_steps'],config_change=change))
out=ROOT/'reports/return_dock';out.mkdir(exist_ok=True); (out/'batch.json').write_text(json.dumps(jobs,indent=2)); print(json.dumps(jobs,indent=2))
