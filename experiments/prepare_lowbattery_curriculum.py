"""Matched continuation from 40-dirt last policy using real low-battery states."""
import json
import torch
from pathlib import Path
from scale50_diagnostics import load_env
from trace_last_policy import load_actor
ROOT=Path(__file__).resolve().parent
torch.set_num_threads(1)
parentfolder=next((ROOT/'logs/kaggle/targeted_curriculum/s1-50x50-target-p5-s0-5m').rglob('manifest.json')).parent
cfg=json.loads((parentfolder/'manifest.json').read_text())['config']
ns=load_env((parentfolder/'source_snapshot.py').read_text())
env=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**{**cfg,'replay_probability':0.,'max_steps':20000}));env.reset(seed=2026)
predict=load_actor(parentfolder/'last_model.zip');states=[]
for step in range(15820):
 if step in (14000,14500,15000,15500,15819):
  states.append(dict(step=step,pos=list(env.pos),battery=env.battery,dirt=[[list(p),float(d)] for p,d in env.dirt.items()]))
 env.step(predict(env._obs())[0])
assert len(states)==5 and all(0<s['battery']<20 for s in states)
prepared=(ROOT/'kaggle/s1-50x50-resume-p25-h10000-s0-10m/train.py').read_text()
prepared='\n'.join(('        replay_states = '+repr(states)) if line.startswith('        replay_states = ') else line for line in prepared.splitlines())+'\n'
prepared=prepared.replace('n_epochs=4','n_epochs=1')
# Include extended deployment evaluation, independently from curriculum resets.
needle='        for label,eval_config in conditions.items():'
assert needle in prepared
prepared=prepared.replace(needle,"        conditions['extended_b100'] = TaskConfig(**{**asdict(config), 'replay_probability':0., 'initial_battery':(100.,100.), 'max_steps':20000})\n"+needle)
testns=load_env(prepared)
for p in (0.,1.):
 e=testns['StandaloneCleaningRobotEnv'](testns['TaskConfig'](**{**cfg,'replay_probability':p}));e.reset(seed=2026)
 assert (e.pos==e.dock)==(p==0)
 if p==0:assert e.battery==100 and sum(e.dirt.values())==2423
 else:assert e.battery<20
b=(ROOT/'prepare_finetune50.py').read_text()
start=b.index('parent=');end=b.index('payload=');b=b[:start]+"parent=prepared_parent\n"+b[end:]
start=b.index('source=');end=b.index('source=source.replace',start);b=b[:start]+"source=prepared_source\n"+b[end:]
start=b.index('base=');end=b.index('jobs=[]',start);b=b[:start]+"base=prepared_config\n"+b[end:]
b=b.replace('for prob in (0.,.1):','for prob in (0.,.05,.15):')
b=b.replace("for lr in ('0.00001','0.00003'):","for lr in ('0.000003',):")
b=b.replace("slug=f's1-50x50-ft-p{int(prob*100)}-lr{1 if lr==\"0.00001\" else 3}-s0-5m'","slug=f's1-50x50-lowbat-p{int(prob*100)}-s0-5m'")
b=b.replace("'--final-learning-rate','.000001'","'--final-learning-rate','.0000003'")
b=b.replace("'--checkpoint-freq','1000000'","'--checkpoint-freq','500000'")
b=b.replace('parent_training_steps=10000000','parent_training_steps=20002432')
b=b.replace('/working/finetune50','/working/lowbattery_curriculum').replace("ROOT/'reports/finetune50'","ROOT/'reports/lowbattery_curriculum'")
exec(compile(b,'lowbattery_builder','exec'),dict(__file__=__file__,prepared_parent=parentfolder/'last_model.zip',prepared_source=prepared,prepared_config=cfg))
(ROOT/'reports/lowbattery_curriculum/states.json').write_text(json.dumps(states))
print('Verified normal and curriculum resets; source states:',[(s['step'],s['battery']) for s in states])
