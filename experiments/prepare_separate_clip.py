"""Matched clipping ablation; all other settings use cfast/edecay."""
import base64,hashlib,json,zlib
from pathlib import Path
root=Path(__file__).resolve().parent
base=root/'kaggle/s1-50-charge-cfast-edecay-s1-5m'
original=(base/'train.py').read_text()
old="""            total=original_clip(parameters,max_norm,*args,**kwargs)
            measurements.append(dict(actor_norm=norms['actor']**.5,critic_norm=norms['critic']**.5,clip_factor=min(1.,float(max_norm)/(float(total)+1e-6))))"""
new="""            parameters=list(parameters)
            actor=[p for n,p in self.policy.named_parameters() if not ('mlp_extractor.value_net.' in n or n.startswith('value_net.'))]
            critic=[p for n,p in self.policy.named_parameters() if ('mlp_extractor.value_net.' in n or n.startswith('value_net.'))]
            assert {id(p) for p in parameters} == {id(p) for p in actor+critic}
            total=(norms['actor']+norms['critic'])**.5
            if SEPARATE_CLIP:
                original_clip(actor,max_norm,*args,**kwargs)
                original_clip(critic,max_norm,*args,**kwargs)
                af=min(1.,float(max_norm)/(norms['actor']**.5+1e-6))
                cf=min(1.,float(max_norm)/(norms['critic']**.5+1e-6))
            else:
                original_clip(parameters,max_norm,*args,**kwargs)
                af=cf=min(1.,float(max_norm)/(total+1e-6))
            measurements.append(dict(actor_norm=norms['actor']**.5,critic_norm=norms['critic']**.5,actor_clip_factor=af,critic_clip_factor=cf))"""
assert original.count(old)==1
source=original.replace(old,new)
parent=next((root/'logs/kaggle/lowbattery_curriculum/p5').rglob('last_model.zip'))
cfg=json.loads((base/'task.json').read_text());jobs=[]
for label,separate in [('shared',False),('separate',True)]:
    slug=f's1-50-charge-clip-{label}-s1-5m'
    src=source.replace('class VisitedLRPPO(PPO):',f'SEPARATE_CLIP={separate!r}\n\nclass VisitedLRPPO(PPO):')
    src=src.replace('shared_grad_clip=.5','gradient_clip_mode='+repr(label)+',max_grad_norm=.5')
    compile(src,slug,'exec')
    args=json.loads((base/'launch_args.json').read_text())
    for flag,value in {'--run-name':slug,'--output-root':'/kaggle/working/charge_clip'}.items():args[args.index(flag)+1]=value
    packed=base64.b64encode(zlib.compress(src.encode(),9)).decode();payload=base64.b64encode(parent.read_bytes()).decode()
    code="import base64,zlib,subprocess,sys\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    code+=f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({payload!r}))\nPath('/kaggle/working/train.py').write_bytes(zlib.decompress(base64.b64decode({packed!r})))\nPath('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
    nb=json.loads((base/'run.ipynb').read_text());nb['cells'][0]['source']=code.splitlines(True)
    meta=json.loads((base/'kernel-metadata.json').read_text());meta.update(id='moochy/'+slug,title=slug)
    dest=root/'kaggle'/slug;dest.mkdir(exist_ok=True)
    for name,obj in [('run.ipynb',nb),('task.json',cfg),('launch_args.json',args),('kernel-metadata.json',meta)]: (dest/name).write_text(json.dumps(obj,indent=2))
    (dest/'train.py').write_text(src)
    jobs.append(dict(id=meta['id'],separate_clip=separate,parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest()))
out=root/'reports/charge_clip';out.mkdir(exist_ok=True)
(out/'batch.json').write_text(json.dumps(jobs,indent=2));print(json.dumps(jobs))
