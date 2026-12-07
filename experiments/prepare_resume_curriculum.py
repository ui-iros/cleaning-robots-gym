"""Seed-zero pilots: reset into recorded late states, taper to normal starts."""
import json
import torch
from pathlib import Path
from scale50_diagnostics import load_env
from trace_last_policy import load_actor
ROOT=Path(__file__).resolve().parent
torch.set_num_threads(1)
folder=next((ROOT/'logs/kaggle/return_dock/s1-50x50-return-charge20-s0-10m').rglob('manifest.json')).parent
cfg=json.loads((folder/'manifest.json').read_text())['config']
ns=load_env((folder/'source_snapshot.py').read_text())
env=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**cfg));env.reset(seed=2026)
actor=load_actor(folder/'last_model.zip');states=[]
for step in range(7501):
 if step in (3000,4000,5000,5800,6500,7000,7500):
  states.append(dict(step=step,pos=list(env.pos),battery=env.battery,dirt=[[list(p),float(d)] for p,d in env.dirt.items()]))
 env.step(actor(env._obs())[0])
source=(ROOT/'kaggle/s1-50x50-credit-creditlong-s0-10m/train.py').read_text()
source=source.replace('class TaskConfig:\n','class TaskConfig:\n    replay_probability: float = 0.\n',1)
source=source.replace('    def reset(self,*,seed=None,options=None):', '''    def set_training_progress(self, progress):
        self.training_progress = progress

    def reset(self,*,seed=None,options=None):''',1)
needle='        self.initial_dirt = float(self.dirt.data.sum())'
insert=f'''        replay_states = {states!r}
        progress = getattr(self, 'training_progress', 0.)
        probability = c.replay_probability * max(0., 1.-progress/.8)
        if probability > 0 and self.np_random.random() < probability:
            state = replay_states[int(self.np_random.integers(len(replay_states)))]
            self.pos = tuple(state['pos'])
            self.battery = state['battery']
            self.reset_battery = self.battery
            self.dirt = ArrayDirt({{tuple(p):d for p,d in state['dirt']}})
'''
assert needle in source;source=source.replace(needle,insert+needle,1)
source=source.replace('    def _on_rollout_start(self):\n','    def _on_rollout_start(self):\n        self.training_env.env_method("set_training_progress", self.num_timesteps/self.total_timesteps)\n',1)
# All evaluation configs disable the training reset curriculum.
source=source.replace("'initial_battery':(100.,100.)", "'initial_battery':(100.,100.), 'replay_probability':0.")
source=source.replace("conditions={'native':config,", "conditions={'native':TaskConfig(**{**asdict(config), 'replay_probability':0.}),")
compile(source,'resume_source','exec')
# Verify seeded replay and normal evaluation starts before packaging.
testns=load_env(source)
for prob in (0.,1.):
 e=testns['StandaloneCleaningRobotEnv'](testns['TaskConfig'](**{**cfg,'replay_probability':prob}))
 e.reset(seed=2026)
 assert (e.pos==e.dock) == (prob==0.)
 e.set_training_progress(.8);e.reset(seed=2026)
 assert e.pos==e.dock and e.battery==100 and sum(e.dirt.values())==2423
builder=(ROOT/'prepare_return_dock_batch.py').read_text()
start=builder.index('source=');end=builder.index('jobs=[]')
variants=[(f'p{int(p*100)}-h{h}',{'replay_probability':p,'max_steps':h}) for p in (.25,.75) for h in (6000,10000,14000)]
builder=builder[:start]+"source=prepared_source\nbase=prepared_base\nvariants=prepared_variants\n"+builder[end:]
builder=builder.replace('return_dock','resume_curriculum').replace("-return-","-resume-")
builder=builder.replace("owner='chevin77'", "owner='chevin77' if change['replay_probability']==.25 else 'moochy'")
exec(compile(builder,'resume_builder','exec'),dict(__file__=__file__,prepared_source=source,prepared_base=cfg,prepared_variants=variants))
