"""Five one-factor tests against the completed branchpoint seed-0 control."""
import base64,hashlib,json,zlib
from pathlib import Path
from scale50_diagnostics import load_env
root=Path(__file__).resolve().parent
base=root/'kaggle/s1-50x50-branchpoint-branch-s0-5m'
parent=next((root/'logs/kaggle/lowbattery_curriculum/p5').rglob('last_model.zip'))
variants={
 'lrsmall':{'--learning-rate':'0.000001','--final-learning-rate':'0.0000001'},
 'gamma999':{'--gamma':'.999'},
 'roll1024':{'--rollout-steps':'1024'},
 'noreplay':{},
 'entropy01':{'--ent-coef':'.01','--final-ent-coef':'.01'},
}
jobs=[]
for label,changes in variants.items():
    src=(base/'train.py').read_text()
    cfg=json.loads((base/'task.json').read_text())
    args=json.loads((base/'launch_args.json').read_text())
    if label=='noreplay':cfg['replay_probability']=0.
    for flag,val in changes.items():args[args.index(flag)+1]=val
    # Record diagnostic branch probabilities at each evaluation without influencing training.
    observations=json.loads((root/'reports/lowbattery_curriculum/p5_missed_branches.json').read_text())['rows']
    obs=[r['observation'] for r in observations]
    snippet=f"""        with torch.no_grad():
            branch_obs = torch.tensor({obs!r}, dtype=torch.float32, device=self.model.device)
            branch_probs = self.model.policy.get_distribution(branch_obs).distribution.probs.cpu().numpy().tolist()
        with (self.out/'branch_probabilities.jsonl').open('a') as branch_file:
            branch_file.write(json.dumps(dict(timesteps=self.num_timesteps, probabilities=branch_probs))+'\\n')
"""
    needle="        save_rows(self.out/'policy_eval.csv', self.history)"
    assert src.count(needle)==1
    src=src.replace(needle,needle+'\n'+snippet)
    compile(src,'train','exec')
    ns=load_env(src)
    e=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**{**cfg,'replay_probability':0.}))
    e.reset(seed=2026)
    assert e.battery==100 and sum(e.dirt.values())==2423
    slug=f's1-50x50-bneck-{label}-s0-5m'
    dest=root/'kaggle'/slug;dest.mkdir(exist_ok=False)
    args[args.index('--run-name')+1]=slug
    args[args.index('--output-root')+1]='/kaggle/working/bottleneck'
    packed=base64.b64encode(zlib.compress(src.encode(),9)).decode()
    payload=base64.b64encode(parent.read_bytes()).decode()
    code="import base64,zlib,subprocess,sys\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    code+=f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({payload!r}))\nPath('/kaggle/working/train.py').write_bytes(zlib.decompress(base64.b64decode({packed!r})))\nPath('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
    nb=json.loads((base/'run.ipynb').read_text());nb['cells'][0]['source']=code.splitlines(True)
    meta=json.loads((base/'kernel-metadata.json').read_text());meta.update(id='moochy/'+slug,title=slug)
    for name,obj in [('run.ipynb',nb),('task.json',cfg),('launch_args.json',args),('kernel-metadata.json',meta)]:
        (dest/name).write_text(json.dumps(obj,indent=2))
    (dest/'train.py').write_text(src)
    jobs.append(dict(id=meta['id'],changes=changes,replay_probability=cfg['replay_probability'],parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest()))
out=root/'reports/bottleneck';out.mkdir(exist_ok=True)
(out/'batch.json').write_text(json.dumps(dict(control='moochy/s1-50x50-branchpoint-branch-s0-5m',jobs=jobs,validation='compiled and checked normal evaluation reset'),indent=2))
print(json.dumps(jobs))
