import base64,hashlib,json,zlib
from pathlib import Path
root=Path(__file__).resolve().parent
base=root/'kaggle/s1-50-charge-cfast-edecay-s1-5m'
src=(base/'train.py').read_text()
parent=next((root/'logs/kaggle/lowbattery_curriculum/p5').rglob('last_model.zip'))
cfg=json.loads((base/'task.json').read_text()); slug='s1-50-charge-explore10-s1-5m'
src=src.replace("    stagnation_beta: float = 0.","    stagnation_beta: float = 0.\n    charge_explore_probability: float = 0.")
src=src.replace("        a = int(action)\n        c = self.config", "        a = int(action)\n        c = self.config\n        if c.charge_explore_probability>0 and self.pos==self.dock and self.battery<=.2*c.capacity and self.np_random.random()<c.charge_explore_probability: a=5")
compile(src,slug,'exec')
args=json.loads((base/'launch_args.json').read_text());args[args.index('--run-name')+1]=slug;args[args.index('--output-root')+1]='/kaggle/working/charge_explore';cfg['charge_explore_probability']=.1
packed=base64.b64encode(zlib.compress(src.encode(),9)).decode();payload=base64.b64encode(parent.read_bytes()).decode()
code="import base64,zlib,subprocess,sys\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"+f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({payload!r}))\nPath('/kaggle/working/train.py').write_bytes(zlib.decompress(base64.b64decode({packed!r})))\nPath('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
nb=json.loads((base/'run.ipynb').read_text());nb['cells'][0]['source']=code.splitlines(True);meta=json.loads((base/'kernel-metadata.json').read_text());meta.update(id='moochy/'+slug,title=slug);dest=root/'kaggle'/slug;dest.mkdir(exist_ok=True)
for name,obj in [('run.ipynb',nb),('task.json',cfg),('launch_args.json',args),('kernel-metadata.json',meta)]: (dest/name).write_text(json.dumps(obj,indent=2))
(dest/'train.py').write_text(src);(root/'reports/charge_explore').mkdir(exist_ok=True);(root/'reports/charge_explore/batch.json').write_text(json.dumps({'id':meta['id'],'probability':.1}));print(meta['id'])
