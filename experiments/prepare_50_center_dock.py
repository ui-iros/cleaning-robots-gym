"""Prepare a single 50x50 central-dock ablation using the best Stage 1 PPO."""
import base64, hashlib, json, zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'kaggle/s1-50-local14-alpha40-ent005-rollout1024-s2'
SRC = (BASE / 'train.py').read_text(encoding='utf-8')
SRC = SRC.replace('    grid_size: int = 4\n    max_steps:', '    grid_size: int = 4\n    dock: tuple = (1,1)\n    max_steps:', 1)
SRC = SRC.replace('        self.dock = (1,1)', '        self.dock = tuple(self.config.dock)', 1)
SRC = SRC.replace("        self.capacity = c.capacity\n        self.dock", "        self.capacity = c.capacity\n        if len(c.dock) != 2 or not all(1 <= int(v) <= c.grid_size for v in c.dock):\n            raise ValueError('Dock must be an in-grid coordinate')\n        self.dock", 1)
SH = hashlib.sha256(SRC.encode()).hexdigest()
PARENT = next((ROOT / 'logs/kaggle/alpha_entropy/s1-50-local14-alpha40-ent005-s2').rglob('parent_model.zip'))
PB = base64.b64encode(PARENT.read_bytes()).decode()
CFG = json.loads((BASE / 'task.json').read_text(encoding='utf-8'))
CFG.update({'grid_size': 50, 'max_steps': 10000, 'dock': [25,25]})
slug = 's1-50-center-dock-a40-e005-seed2'
owner = 'moochy'
args = ['--config','/kaggle/working/task.json','--seed','2','--timesteps','2000000','--reward-scale','.01','--gamma','.995','--gae-lambda','.995','--rollout-steps','1024','--ent-coef','.005','--final-ent-coef','.005','--learning-rate','3e-6','--final-learning-rate','3e-7','--clip-range','.05','--eval-freq','250000','--checkpoint-freq','250000','--n-envs','8','--threads','1','--run-name',slug,'--output-root','/kaggle/working/stage1_center_dock','--grid','50','--horizon','10000']
code = "import base64,zlib,subprocess,sys,hashlib\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
pack = base64.b64encode(zlib.compress(SRC.encode(),9)).decode()
code += f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({PB!r}))\nPath('/kaggle/working/train.py').write_bytes(zlib.decompress(base64.b64decode({pack!r})))\nassert hashlib.sha256(Path('/kaggle/working/train.py').read_bytes()).hexdigest()=={SH!r}\nPath('/kaggle/working/task.json').write_text({json.dumps(CFG)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
nb = dict(cells=[dict(cell_type='markdown',metadata={},source=['# 50x50 central-dock ablation\n','Only dock location changes: `(25,25)` instead of `(1,1)`.\n']),dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=code.splitlines(True))],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5)
meta = dict(id=f'{owner}/{slug}',title=slug,code_file='run.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=True,dataset_sources=[],competition_sources=[],kernel_sources=[])
dest = ROOT / 'kaggle' / slug; dest.mkdir(exist_ok=True)
(dest/'run.ipynb').write_text(json.dumps(nb,indent=2),encoding='utf-8')
(dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
(dest/'task.json').write_text(json.dumps(CFG,indent=2),encoding='utf-8')
(dest/'launch_args.json').write_text(json.dumps(args,indent=2),encoding='utf-8')
(dest/'train.py').write_text(SRC,encoding='utf-8')
report = ROOT/'reports'/'stage1_center_dock'; report.mkdir(exist_ok=True)
(report/'manifest.json').write_text(json.dumps(dict(id=f'{owner}/{slug}',seed=2,grid=50,dock=[25,25],baseline_dock=[1,1],horizon=10000,timesteps=2000000,alpha_global=40,entropy=.005,rollout=1024,parent_sha256=hashlib.sha256(PARENT.read_bytes()).hexdigest(),source_sha256=SH),indent=2),encoding='utf-8')
print(json.dumps(dict(id=f'{owner}/{slug}',source_sha256=SH,dock=[25,25]),indent=2))
