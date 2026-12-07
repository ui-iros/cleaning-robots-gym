import base64,hashlib,json,zlib
from pathlib import Path
root=Path(__file__).resolve().parent;base=root/'kaggle/s1-50-charge-cfast-edecay-s1-5m';src0=(base/'train.py').read_text();parent=next((root/'logs/kaggle/lowbattery_curriculum/p5').rglob('last_model.zip'));cfg=json.loads((base/'task.json').read_text());jobs=[]
for label,reset in [('actor5x',False),('actor_reset_fixed',True)]:
 src=src0.replace("old_lr=self.lr_schedule(self._current_progress_remaining)","old_lr=(1.5e-6+(3e-7-1.5e-6)*self._current_progress_remaining) if ACTOR5X else self.lr_schedule(self._current_progress_remaining)").replace('class VisitedLRPPO(PPO):',f'ACTOR5X={label=="actor5x"!r}\n\nclass VisitedLRPPO(PPO):')
 if reset: src=src.replace("assert all(torch.equal(v.cpu(), weights[k].cpu()) for k,v in model.policy.state_dict().items())","assert all(torch.equal(v.cpu(), weights[k].cpu()) for k,v in model.policy.state_dict().items())\n    with torch.no_grad(): model.policy.action_net.weight.normal_(0.,0.01); model.policy.action_net.bias.zero_()")
 slug=f's1-50-charge-{label}-s1-5m';compile(src,slug,'exec');args=json.loads((base/'launch_args.json').read_text())
 for flag,value in {'--run-name':slug,'--output-root':'/kaggle/working/actor_followup'}.items():args[args.index(flag)+1]=value
 packed=base64.b64encode(zlib.compress(src.encode(),9)).decode();payload=base64.b64encode(parent.read_bytes()).decode();code="import base64,zlib,subprocess,sys\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"+f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({payload!r}))\nPath('/kaggle/working/train.py').write_bytes(zlib.decompress(base64.b64decode({packed!r})))\nPath('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
 nb=json.loads((base/'run.ipynb').read_text());nb['cells'][0]['source']=code.splitlines(True);meta=json.loads((base/'kernel-metadata.json').read_text());meta.update(id='moochy/'+slug,title=slug);dest=root/'kaggle'/slug;dest.mkdir(exist_ok=True)
 for name,obj in [('run.ipynb',nb),('task.json',cfg),('launch_args.json',args),('kernel-metadata.json',meta)]: (dest/name).write_text(json.dumps(obj,indent=2))
 (dest/'train.py').write_text(src);jobs.append(meta['id'])
(root/'reports/actor_followup').mkdir(exist_ok=True);(root/'reports/actor_followup/batch.json').write_text(json.dumps(jobs));print(jobs)
