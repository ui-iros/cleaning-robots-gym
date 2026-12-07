"""Matched continuation from 54-dirt last model; reset-only targeted curriculum."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
report=json.loads((ROOT/'reports/targeted_curriculum/diagnosis.json').read_text())
valid={r['step'] for r in report if r['better'] and r['outcomes']['toward_dirt']['dirt']<r['outcomes']['policy']['dirt'] and r['outcomes']['toward_dirt']['return_gamma999']>r['outcomes']['policy']['return_gamma999']}
states=[s for s in json.loads((ROOT/'reports/targeted_curriculum/states.json').read_text()) if s['step'] in valid]
assert states
parentfolder=next((ROOT/'logs/kaggle/small_updates/s1-50x50-small-e1-lr1-s0-5m').rglob('manifest.json')).parent
prepared=(ROOT/'kaggle/s1-50x50-resume-p25-h10000-s0-10m/train.py').read_text()
lines=prepared.splitlines()
lines=[('        replay_states = '+repr(states)) if line.startswith('        replay_states = ') else line for line in lines]
prepared='\n'.join(lines)+'\n'
prepared=prepared.replace('n_epochs=4','n_epochs=1')
b=(ROOT/'prepare_finetune50.py').read_text()
start=b.index('parent=');end=b.index('payload=')
b=b[:start]+"parent=prepared_parent\n"+b[end:]
start=b.index('source=');end=b.index('source=source.replace',start)
b=b[:start]+"source=prepared_source\n"+b[end:]
start=b.index('base=');end=b.index('jobs=[]',start)
b=b[:start]+"base=prepared_config\n"+b[end:]
b=b.replace('for prob in (0.,.1):','for prob in (0.,.05,.15):')
b=b.replace("for lr in ('0.00001','0.00003'):","for lr in ('0.000003',):")
b=b.replace("slug=f's1-50x50-ft-p{int(prob*100)}-lr{1 if lr==\"0.00001\" else 3}-s0-5m'","slug=f's1-50x50-target-p{int(prob*100)}-s0-5m'")
b=b.replace("'--final-learning-rate','.000001'","'--final-learning-rate','.0000003'")
b=b.replace("'--checkpoint-freq','1000000'","'--checkpoint-freq','500000'")
b=b.replace('parent_training_steps=10000000','parent_training_steps=15001216')
b=b.replace('/working/finetune50','/working/targeted_curriculum').replace("ROOT/'reports/finetune50'","ROOT/'reports/targeted_curriculum'")
exec(compile(b,'targeted_builder','exec'),dict(__file__=__file__,prepared_parent=parentfolder/'last_model.zip',prepared_source=prepared,prepared_config=json.loads((parentfolder/'manifest.json').read_text())['config']))
print('Validated curriculum source steps:',sorted(valid))
