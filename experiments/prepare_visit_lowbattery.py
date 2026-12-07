"""20% low-battery dock resets; keep evaluation at full battery."""
from pathlib import Path
root=Path(__file__).resolve().parent
builder=(root/'prepare_visit_split.py').read_text()
needle="src=(base/'train.py').read_text()"
injection='''
# Curriculum is gated explicitly so callback and final evaluation remain standard.
src=src.replace('    replay_probability: float = 0.', '    charging_curriculum: bool = False\\n    replay_probability: float = 0.')
old='        self.reset_battery = self.battery'
new="""        if c.charging_curriculum and self.np_random.random() < .2:
            self.battery = 0. if self.np_random.random() < .25 else float(self.np_random.uniform(1.,20.))
        self.reset_battery = self.battery"""
assert old in src
src=src.replace(old,new,1)
src=src.replace("'replay_probability':0.","'replay_probability':0., 'charging_curriculum':False")
'''
builder=builder.replace(needle,needle+'\n'+injection)
builder=builder.replace("cfg=json.loads((base/'task.json').read_text());args=", "cfg=json.loads((base/'task.json').read_text());cfg['charging_curriculum']=True;args=")
builder=builder.replace('s1-50x50-visit-splitlr-s1-5m','s1-50x50-visit-lowbattery-s1-5m')
builder=builder.replace('/kaggle/working/visit_splitlr','/kaggle/working/visit_lowbattery')
builder=builder.replace("reports/visit_splitlr","reports/visit_lowbattery")
builder=builder.replace("control='moochy/s1-50x50-verified-visited-s1-5m'","control='moochy/s1-50x50-visit-splitlr-s1-5m'")
# Validate sampled reset distribution and explicit eval disabling before packaging.
validation='''
from scale50_diagnostics import load_env
ns=load_env(src)
testcfg=json.loads((base/'task.json').read_text());testcfg['charging_curriculum']=True
testenv=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**testcfg))
samples=[]
for seed in range(100):
    testenv.reset(seed=seed);samples.append(testenv.battery)
assert any(b==0 for b in samples) and any(0<b<20 for b in samples) and any(b==100 for b in samples)
testcfg['charging_curriculum']=False
evalenv=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**testcfg))
for seed in range(20):
    evalenv.reset(seed=seed);assert evalenv.battery==100
print('Reset validation passed: zero/low/full train batteries, full-only evaluation',flush=True)
'''
builder=builder.replace("cfg=json.loads((base/'task.json').read_text());cfg['charging_curriculum']=True;args=",validation+"\ncfg=json.loads((base/'task.json').read_text());cfg['charging_curriculum']=True;args=")
exec(compile(builder,str(root/'prepare_visit_split.py'),'exec'))
