"""Matched P5 continuations: original reset curriculum vs clean-cell branch states."""
import base64
import hashlib
import json
import zlib
from pathlib import Path
import numpy as np
import torch
from scale50_diagnostics import load_env
from trace_last_policy import load_actor

root = Path(__file__).resolve().parent
base = root/'kaggle/s1-50x50-p5next-control-s0-5m'
source = (base/'train.py').read_text()
cfg = json.loads((base/'task.json').read_text())
parent = next((root/'logs/kaggle/lowbattery_curriculum/p5').rglob('last_model.zip'))
diagnosis = json.loads((root/'reports/lowbattery_curriculum/p5_missed_branches.json').read_text())
wanted = {r['step']-1:r for r in diagnosis['rows']}
ns = load_env(source)
e = ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**{**cfg,'replay_probability':0.}))
e.reset(seed=2026)
predict = load_actor(parent)
torch.set_num_threads(1)
states = []
for t in range(max(wanted)+1):
    if t in wanted:
        row = wanted[t]
        assert e.dirt.get(e.pos,0)==0
        assert list(e.pos)==row['pos']
        np.testing.assert_allclose(e._obs(), row['observation'], atol=1e-7)
        states.append(dict(step=t,pos=list(e.pos),battery=e.battery,
                           dirt=[[list(p),float(d)] for p,d in e.dirt.items()]))
    e.step(predict(e._obs())[0])
assert len(states)==10
jobs=[]
for label in ('control','branch'):
    src=source
    if label=='branch':
        assert sum(l.startswith('        replay_states = ') for l in src.splitlines())==1
        src='\n'.join('        replay_states = '+repr(states) if l.startswith('        replay_states = ') else l for l in src.splitlines())+'\n'
    compile(src,'train','exec')
    test=load_env(src)
    normal=test['StandaloneCleaningRobotEnv'](test['TaskConfig'](**{**cfg,'replay_probability':0.}))
    normal.reset(seed=2026)
    assert normal.battery==100 and sum(normal.dirt.values())==2423
    if label=='branch':
        replay=test['StandaloneCleaningRobotEnv'](test['TaskConfig'](**{**cfg,'replay_probability':1.}))
        for seed in range(20):
            replay.reset(seed=seed)
            assert replay.dirt.get(replay.pos,0)==0
            assert any(tuple(s['pos'])==replay.pos and abs(s['battery']-replay.battery)<1e-8 for s in states)
    slug=f's1-50x50-branchpoint-{label}-s0-5m'
    dest=root/'kaggle'/slug
    dest.mkdir(exist_ok=False)
    args=json.loads((base/'launch_args.json').read_text())
    args[args.index('--run-name')+1]=slug
    args[args.index('--output-root')+1]='/kaggle/working/branchpoint'
    payload=base64.b64encode(parent.read_bytes()).decode()
    code="import base64,zlib,subprocess,sys\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    compressed=base64.b64encode(zlib.compress(src.encode(),9)).decode()
    code+=f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({payload!r}))\nPath('/kaggle/working/train.py').write_bytes(zlib.decompress(base64.b64decode({compressed!r})))\nPath('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
    nb=json.loads((base/'run.ipynb').read_text())
    nb['cells'][0]['source']=code.splitlines(True)
    meta=json.loads((base/'kernel-metadata.json').read_text())
    meta.update(id='moochy/'+slug,title=slug)
    for name,obj in [('run.ipynb',nb),('task.json',cfg),('launch_args.json',args),('kernel-metadata.json',meta)]:
        (dest/name).write_text(json.dumps(obj,indent=2))
    (dest/'train.py').write_text(src)
    jobs.append(dict(id=meta['id'],label=label,parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest()))
out=root/'reports/branchpoint'
out.mkdir(exist_ok=True)
(out/'states.json').write_text(json.dumps(states))
(out/'batch.json').write_text(json.dumps(dict(jobs=jobs,states=len(states),replay_probability=cfg['replay_probability'],validation='syntax, exact diagnostic observations, normal reset, 20 replay resets passed'),indent=2))
print(json.dumps(jobs))
