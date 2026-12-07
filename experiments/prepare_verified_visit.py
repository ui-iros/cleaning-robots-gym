"""Matched pilots; append nine local visit bits without shifting parent features."""
import base64,hashlib,io,json,zipfile,zlib
from pathlib import Path
import numpy as np
import torch
from scale50_diagnostics import load_env
root=Path(__file__).resolve().parent
base=root/'kaggle/s1-50x50-bneck-entropy01-s0-5m'
parent=next((root/'logs/kaggle/lowbattery_curriculum/p5').rglob('last_model.zip'))
original=(base/'train.py').read_text()
out=root/'reports/verified_visit';out.mkdir(exist_ok=True)
jobs=[]
for label in ('baseline','visited'):
    src=original
    # Old diagnostic probes contain 14 features; replace with actual rollout probes already logged.
    a=src.index('        with torch.no_grad():\n            branch_obs')
    b=src.index('        if self.critic_observations is not None:',a)
    src=src[:a]+src[b:]
    cfg=json.loads((base/'task.json').read_text());cfg['replay_probability']=0.
    if label=='visited':
        src=src.replace('(observation_features,),dtype=np.float32','(observation_features+9,),dtype=np.float32')
        src=src.replace('    def _obs(self):','    def _obs(self):\n        return np.concatenate([self._base_obs(), np.array([1. if (self.pos[0]+dr,self.pos[1]+dc) in self.visited else -1. for dr,dc in self.LOCAL_OFFSETS],dtype=np.float32)])\n\n    def _base_obs(self):')
        src=src.replace('        self.pos = self.dock\n        self.battery =','        self.pos = self.dock\n        self.visited = {self.dock}\n        self.battery =')
        src=src.replace('        self.steps += 1\n','        self.visited.add(self.pos)\n        self.steps += 1\n')
        adapter="""    for key in ('mlp_extractor.policy_net.0.weight','mlp_extractor.value_net.0.weight'):
        old = weights[key]
        expanded = torch.zeros((old.shape[0],old.shape[1]+9),dtype=old.dtype)
        expanded[:,:old.shape[1]] = old
        weights[key] = expanded
"""
        src=src.replace('    model.policy.load_state_dict(weights, strict=True)',adapter+'    model.policy.load_state_dict(weights, strict=True)')
    compile(src,'pilot','exec')
    ns=load_env(src);env=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**cfg));obs,_=env.reset(seed=2026)
    oldns=load_env(original);oldenv=oldns['StandaloneCleaningRobotEnv'](oldns['TaskConfig'](**cfg));oldobs,_=oldenv.reset(seed=2026)
    with zipfile.ZipFile(parent) as z:weights=torch.load(io.BytesIO(z.read('policy.pth')),map_location='cpu',weights_only=True)
    for t in range(200):
        assert env.observation_space.contains(obs)
        np.testing.assert_array_equal(obs[:14],oldobs)
        for key in ('mlp_extractor.policy_net.0.weight','mlp_extractor.value_net.0.weight'):
            w=weights[key];wide=torch.zeros(w.shape[0],len(obs));wide[:,:14]=w
            torch.testing.assert_close(wide@torch.tensor(obs),w@torch.tensor(oldobs),rtol=1e-5,atol=1e-6)
        obs,r,_,_,_=env.step(t%7);oldobs,oldr,_,_,_=oldenv.step(t%7);assert r==oldr
    args=json.loads((base/'launch_args.json').read_text())
    changes={'--seed':'1','--final-ent-coef':'.001','--learning-rate':'.0000003','--final-learning-rate':'.00000003'}
    slug=f's1-50x50-verified-{label}-s1-5m'
    changes.update({'--run-name':slug,'--output-root':'/kaggle/working/verified_visit'})
    for k,v in changes.items():args[args.index(k)+1]=v
    dest=root/'kaggle'/slug;dest.mkdir(exist_ok=False)
    packed=base64.b64encode(zlib.compress(src.encode(),9)).decode();payload=base64.b64encode(parent.read_bytes()).decode()
    code="import base64,zlib,subprocess,sys\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    code+=f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({payload!r}))\nPath('/kaggle/working/train.py').write_bytes(zlib.decompress(base64.b64decode({packed!r})))\nPath('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
    nb=json.loads((base/'run.ipynb').read_text());nb['cells'][0]['source']=code.splitlines(True)
    meta=json.loads((base/'kernel-metadata.json').read_text());meta.update(id='moochy/'+slug,title=slug)
    for name,obj in [('run.ipynb',nb),('task.json',cfg),('launch_args.json',args),('kernel-metadata.json',meta)]: (dest/name).write_text(json.dumps(obj,indent=2))
    (dest/'train.py').write_text(src)
    jobs.append(dict(id=meta['id'],features=len(obs),args=args,parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),replay_probability=0,validation='200 steps reward/old-observation parity and actor/critic first-layer parity with zero new columns'))
(out/'batch.json').write_text(json.dumps(jobs,indent=2));print(json.dumps(jobs))
