"""Matched memory-free 40 transfer and 50 value-loss continuation pilots."""
import ast,base64,hashlib,json,zlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'kaggle/s1-50x50-ent001-seed5-5m'
PARENT=ROOT/'logs/kaggle/ent001_multiseed/seed5/ent001_multiseed/50x50/s1-50x50-ent001-seed5-5m/last_model.zip'
src=(BASE/'train.py').read_text()
src=src.replace('(3,4,7,50)','(3,4,7,40,50)').replace('[3,4,7,50]','[3,4,7,40,50]')
src=src.replace('config.grid_size == 50','config.grid_size in (40,50)').replace('config.grid_size==50','config.grid_size in (40,50)')
# Remove embedded 50-grid reset states: no curriculum and no accidental grid mismatch.
lines=src.splitlines(True)
for node in ast.walk(ast.parse(src)):
 if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='replay_states' for t in node.targets):
  assert node.lineno==node.end_lineno
  lines[node.lineno-1]='        replay_states = []\n'
src=''.join(lines)
src=src.replace('parent_training_steps=25003648','parent_training_steps=5001216')
needle='target_kl=.01,'
assert src.count(needle)==1
jobs=[]
for grid,vf in ((40,.5),(50,.5),(50,.05)):
 slug=f's1-{grid}-local14-vf{str(vf).replace(".","p")}-s2'
 dest=ROOT/'kaggle'/slug;dest.mkdir(exist_ok=True)
 source=src.replace(needle,needle+f' vf_coef={vf},')
 compile(source,slug,'exec')
 cfg=json.loads((BASE/'task.json').read_text());cfg.update(grid_size=grid,max_steps=10000,replay_probability=0)
 args=json.loads((BASE/'launch_args.json').read_text())
 for flag,value in {'--seed':'2','--timesteps':'2000000','--run-name':slug,'--output-root':'/kaggle/working/nomemory4050','--eval-freq':'250000','--checkpoint-freq':'250000'}.items():args[args.index(flag)+1]=value
 args+=['--grid',str(grid),'--horizon','10000']
 digest=hashlib.sha256(source.encode()).hexdigest()
 code="import base64,zlib,subprocess,sys,hashlib\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
 code+=f"Path('/kaggle/working/train.py').write_bytes(zlib.decompress(base64.b64decode({base64.b64encode(zlib.compress(source.encode(),9)).decode()!r})))\n"
 code+=f"assert hashlib.sha256(Path('/kaggle/working/train.py').read_bytes()).hexdigest()=={digest!r}\n"
 code+=f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({base64.b64encode(PARENT.read_bytes()).decode()!r}))\n"
 code+=f"Path('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
 nb=dict(cells=[dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(True))],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5)
 meta=json.loads((BASE/'kernel-metadata.json').read_text());meta.update(id='chevin77/'+slug,title=slug)
 for name,obj in [('run.ipynb',nb),('task.json',cfg),('launch_args.json',args),('kernel-metadata.json',meta)]: (dest/name).write_text(json.dumps(obj,indent=2))
 (dest/'train.py').write_text(source)
 jobs.append(dict(id=meta['id'],grid=grid,vf_coef=vf,seed=2,budget=2000000,parent_sha256=hashlib.sha256(PARENT.read_bytes()).hexdigest(),source_sha256=digest,features=14,replay_probability=0))
out=ROOT/'reports/nomemory4050';out.mkdir(exist_ok=True);(out/'batch.json').write_text(json.dumps(jobs,indent=2))
print(json.dumps(jobs,indent=2))
