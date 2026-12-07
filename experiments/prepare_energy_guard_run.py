"""Package matched p5 control with insufficient-energy transition guard."""
import base64,hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
base=root/'kaggle/s1-50x50-p5next-control-s0-5m'
source=(base/'train.py').read_text()
assert source.count('            if not blocked:')==1
source=source.replace('            if not blocked:', '            if not blocked and self.battery >= discharge_factor*float(c.move_energy[0]):')
source=source.replace('            elif self.dirt[self.pos]>0:', '            elif self.dirt[self.pos]>0 and self.battery >= discharge_factor*float(c.clean_energy[0]):')
source=source.replace("            else:\n                parts['clean'] -= c.waste_penalty", "            elif self.dirt[self.pos]<=0:\n                parts['clean'] -= c.waste_penalty")
source=source.replace("environment_implementation='numpy_static_equivalent_v1'", "environment_implementation='numpy_static_energy_guard_v1'")
compile(source,'energy_guard','exec')
slug='s1-50x50-p5-energyguard-s0-5m'
folder=root/'kaggle'/slug;folder.mkdir(exist_ok=False)
cfg=json.loads((base/'task.json').read_text())
args=json.loads((base/'launch_args.json').read_text())
args[args.index('--run-name')+1]=slug
args[args.index('--output-root')+1]='/kaggle/working/energy_guard'
parent=next((root/'logs/kaggle/lowbattery_curriculum/p5').rglob('last_model.zip'))
payload=base64.b64encode(parent.read_bytes()).decode()
code="import base64,subprocess,sys\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
code+=f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({payload!r}))\nPath('/kaggle/working/train.py').write_text({source!r})\nPath('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
nb=json.loads((base/'run.ipynb').read_text());nb['cells'][0]['source']=code.splitlines(True)
meta=json.loads((base/'kernel-metadata.json').read_text());meta.update(id='moochy/'+slug,title=slug)
for name,obj in [('run.ipynb',nb),('task.json',cfg),('launch_args.json',args),('kernel-metadata.json',meta)]:
    (folder/name).write_text(json.dumps(obj,indent=2))
(folder/'train.py').write_text(source)
report=dict(id=meta['id'],parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),
    control='moochy/s1-50x50-p5next-control-s0-5m',change='Move/Clean cannot change position/dirt without sufficient energy; ordinary action costs retained',paper_transition_ablation=True)
(root/'reports/energy_guard/run.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report))
