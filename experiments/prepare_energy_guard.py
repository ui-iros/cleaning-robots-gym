"""Isolated transition ablation, explicitly different from supplied paper."""
import json
from pathlib import Path
from scale50_diagnostics import load_env
root=Path(__file__).resolve().parent
parent=next((root/'logs/kaggle/lowbattery_curriculum/p5').rglob('source_snapshot.py'))
source=parent.read_text()
assert source.count('            if not blocked:')==1
source=source.replace('            if not blocked:',
    '            if not blocked and self.battery >= discharge_factor*float(c.move_energy[0]):')
source=source.replace('            elif self.dirt[self.pos]>0:',
    '            elif self.dirt[self.pos]>0 and self.battery >= discharge_factor*float(c.clean_energy[0]):')
# Insufficient energy is not a waste-clean event; keep ordinary action cost.
source=source.replace("            else:\n                parts['clean'] -= c.waste_penalty",
    "            elif self.dirt[self.pos]<=0:\n                parts['clean'] -= c.waste_penalty")
ns=load_env(source)
cfg=json.loads((parent.parent/'manifest.json').read_text())['config']
cfg['replay_probability']=0.
def make():
    e=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**cfg));e.reset(seed=2026);return e
e=make();e.battery=0
for _ in range(100):
    _,_,_,_,info=e.step(1)
    assert e.pos==e.dock and not info['battery_depleted']
assert e.depletions==0
e.step(5);assert e.battery==5
e.step(1);assert e.pos!=e.dock
e=make();p=next(p for p,d in e.dirt.items() if d>0);e.pos=p;e.battery=.005
before=e.dirt[p];e.step(4);assert e.dirt[p]==before and e.pos==e.dock and e.depletions==1
e=make();e.battery=.005;e.step(1);assert e.pos==e.dock and e.depletions==1
# Normal-energy trajectories must remain equivalent.
base=load_env(parent.read_text());b=base['StandaloneCleaningRobotEnv'](base['TaskConfig'](**cfg));b.reset(seed=2026)
e=make()
for a in [1,2,4,6,0,3,5]*100:
    r=e.step(a);q=b.step(a)
    assert (r[0]==q[0]).all() and r[1:4]==q[1:4]
out=root/'reports/energy_guard';out.mkdir(exist_ok=True)
(out/'source_snapshot.py').write_text(source)
(out/'validation.json').write_text(json.dumps(dict(zero_battery_move_attempts=100,repeated_relocations=0,
    charge_then_move=True,insufficient_clean_prevented=True,exact_energy_depletion_preserved=True,
    normal_energy_equivalence_steps=700,paper_change=True,training_launched=False),indent=2))
print((out/'validation.json').read_text())
