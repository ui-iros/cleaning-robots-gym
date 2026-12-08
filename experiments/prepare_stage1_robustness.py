import base64, hashlib, json, zlib
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'kaggle/s1-50-local14-alpha40-ent005-rollout1024-s2'
SRC=(BASE/'train.py').read_text(); SH=hashlib.sha256(SRC.encode()).hexdigest()
PARENT=next((ROOT/'logs/kaggle/alpha_entropy/s1-50-local14-alpha40-ent005-s2').rglob('parent_model.zip'))
PB=base64.b64encode(PARENT.read_bytes()).decode(); PACK=base64.b64encode(zlib.compress(SRC.encode(),9)).decode()
CFG=json.loads((BASE/'task.json').read_text())
jobs=[(0,'chevin77'),(1,'chevin77'),(3,'chevin77'),(4,'moochy'),(5,'moochy')]
records=[]
for seed,owner in jobs:
 slug=f's1-50-a40-e005-r1024-seed{seed}'
 dest=ROOT/'kaggle'/slug;dest.mkdir(exist_ok=True)
 args=['--config','/kaggle/working/task.json','--seed',str(seed),'--timesteps','2000000','--reward-scale','.01','--gamma','.995','--gae-lambda','.995','--rollout-steps','1024','--ent-coef','.005','--final-ent-coef','.005','--learning-rate','3e-6','--final-learning-rate','3e-7','--clip-range','.05','--eval-freq','250000','--checkpoint-freq','250000','--n-envs','8','--threads','1','--run-name',slug,'--output-root','/kaggle/working/stage1_robustness','--grid','50','--horizon','10000']
 code="import base64,zlib,subprocess,sys,hashlib\nfrom pathlib import Path\n"+"subprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
 code+=f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({PB!r}))\nPath('/kaggle/working/train.py').write_bytes(zlib.decompress(base64.b64decode({PACK!r})))\nassert hashlib.sha256(Path('/kaggle/working/train.py').read_bytes()).hexdigest()=={SH!r}\nPath('/kaggle/working/task.json').write_text({json.dumps(CFG)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
 nb=dict(cells=[dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(True))],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5)
 meta=dict(id=f'{owner}/{slug}',title=slug,code_file='run.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=True,dataset_sources=[],competition_sources=[],kernel_sources=[])
 for name,obj in [('run.ipynb',nb),('task.json',CFG),('launch_args.json',args),('kernel-metadata.json',meta)]: (dest/name).write_text(json.dumps(obj,indent=2))
 (dest/'train.py').write_text(SRC); records.append(dict(id=meta['id'],seed=seed,slug=slug,owner=owner,alpha=40,entropy=.005,rollout=1024,parent_sha256=hashlib.sha256(PARENT.read_bytes()).hexdigest(),source_sha256=SH))
(ROOT/'reports'/'stage1_robustness').mkdir(exist_ok=True);(ROOT/'reports'/'stage1_robustness'/'batch.json').write_text(json.dumps(records,indent=2));print(json.dumps(records,indent=2))
