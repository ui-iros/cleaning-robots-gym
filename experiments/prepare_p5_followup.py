"""Three matched diagnostic continuations from lowbattery p5 last model."""
import base64, copy, hashlib, json
from pathlib import Path
import torch
from scale50_diagnostics import load_env
from trace_last_policy import load_actor
root=Path(__file__).resolve().parent
parent=next((root/'logs/kaggle/lowbattery_curriculum/p5').rglob('manifest.json')).parent
source=(parent/'source_snapshot.py').read_text()
cfg=json.loads((parent/'manifest.json').read_text())['config']
ns=load_env(source)
env=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**{**cfg,'replay_probability':0.,'max_steps':30000}))
env.reset(seed=2026)
torch.set_num_threads(1)
predict=load_actor(parent/'last_model.zip')
states=[]
for t in range(16000):
    if t in (12000,13000,14000,15000,15500):
        states.append(dict(step=t,pos=list(env.pos),battery=env.battery,dirt=[[list(p),float(d)] for p,d in env.dirt.items()]))
    env.step(predict(env._obs())[0])
assert all(10 < s['battery'] < 30 for s in states)
oldstates=json.loads((root/'reports/lowbattery_curriculum/states.json').read_text())
payload=base64.b64encode((parent/'last_model.zip').read_bytes()).decode()
jobs=[]
for label in ('control','return','coverage'):
    selected=copy.deepcopy(oldstates if label=='control' else states)
    if label=='coverage':
        for s in selected:s['battery']=100.
    src='\n'.join('        replay_states = '+repr(selected) if l.startswith('        replay_states = ') else l for l in source.splitlines())+'\n'
    src=src.replace('parent_training_steps=20002432','parent_training_steps=25003648')
    needle='        for label,eval_config in conditions.items():'
    assert needle in src
    src=src.replace(needle,"        conditions['extended30k_b100'] = TaskConfig(**{**asdict(config), 'replay_probability':0., 'initial_battery':(100.,100.), 'max_steps':30000})\n"+needle)
    compile(src,'train','exec')
    check=load_env(src)
    e=check['StandaloneCleaningRobotEnv'](check['TaskConfig'](**{**cfg,'replay_probability':0.}))
    e.reset(seed=2026)
    assert e.battery==100 and sum(e.dirt.values())==2423
    slug=f's1-50x50-p5next-{label}-s0-5m'
    folder=root/'kaggle'/slug
    folder.mkdir(exist_ok=False)
    args=json.loads((root/'kaggle/s1-50x50-lowbat-p5-s0-5m/launch_args.json').read_text())
    args[args.index('--run-name')+1]=slug
    args[args.index('--output-root')+1]='/kaggle/working/p5_followup'
    code="import base64,subprocess,sys\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    code+=f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({payload!r}))\nPath('/kaggle/working/train.py').write_text({src!r})\nPath('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
    nb=dict(cells=[dict(id='training',cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(True))],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5)
    meta=dict(id=f'moochy/{slug}',title=slug,code_file='run.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=False,enable_internet=True)
    for name,obj in [('run.ipynb',nb),('task.json',cfg),('launch_args.json',args),('kernel-metadata.json',meta),('states.json',selected)]:
        (folder/name).write_text(json.dumps(obj,indent=2))
    (folder/'train.py').write_text(src)
    jobs.append(dict(id=meta['id'],parent_sha256=hashlib.sha256((parent/'last_model.zip').read_bytes()).hexdigest(),label=label))
out=root/'reports/p5_followup'
out.mkdir(exist_ok=True)
(out/'batch.json').write_text(json.dumps(jobs,indent=2))
print(json.dumps(jobs))
