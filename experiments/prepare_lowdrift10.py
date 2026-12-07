import base64, hashlib, json, zlib
from pathlib import Path
root=Path(__file__).resolve().parent
base=root/'kaggle/s1-50x50-bneck-entropy01-s0-5m'
parent=next((root/'logs/kaggle/lowbattery_curriculum/p5').rglob('last_model.zip'))
src=(base/'train.py').read_text(); cfg=json.loads((base/'task.json').read_text()); args0=json.loads((base/'launch_args.json').read_text())
jobs=[]
for seed in range(1,11):
    slug=f's1-50x50-lowdrift-seed{seed}-5m'; dest=root/'kaggle'/slug; dest.mkdir(exist_ok=False)
    args=list(args0); args[args.index('--seed')+1]=str(seed); args[args.index('--run-name')+1]=slug; args[args.index('--output-root')+1]='/kaggle/working/lowdrift'; args[args.index('--learning-rate')+1]='.0000003'; args[args.index('--final-learning-rate')+1]='.00000003'
    packed=base64.b64encode(zlib.compress(src.encode(),9)).decode(); payload=base64.b64encode(parent.read_bytes()).decode()
    code="import base64,zlib,subprocess,sys\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    code+=f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({payload!r}))\nPath('/kaggle/working/train.py').write_bytes(zlib.decompress(base64.b64decode({packed!r})))\nPath('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
    nb=json.loads((base/'run.ipynb').read_text()); nb['cells'][0]['source']=code.splitlines(True)
    meta=json.loads((base/'kernel-metadata.json').read_text()); meta.update(id='moochy/'+slug,title=slug)
    for name,obj in [('run.ipynb',nb),('task.json',cfg),('launch_args.json',args),('kernel-metadata.json',meta)]: (dest/name).write_text(json.dumps(obj,indent=2))
    (dest/'train.py').write_text(src); jobs.append(dict(id=meta['id'],seed=seed,learning_rate='3e-7->3e-8',parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest()))
out=root/'reports/lowdrift10'; out.mkdir(exist_ok=True); (out/'batch.json').write_text(json.dumps(jobs,indent=2)); print(json.dumps(jobs))
