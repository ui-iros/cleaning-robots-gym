import base64, hashlib, json, zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'kaggle' / 's1-50-local14-alpha40-ent005-rollout1024-s2'
SRC = (BASE / 'train.py').read_text()
SRC = SRC.replace('    replay_probability: float = 0.\n',
                  '    replay_probability: float = 0.\n    charging_curriculum: bool = False\n    charge_explore_probability: float = 0.\n', 1)
old_reset = "        self.reset_battery = self.battery\n        map_rng = np.random.default_rng(c.map_seed)"
new_reset = "        if c.charging_curriculum and self.np_random.random() < .8:\n            self.battery = 0. if self.np_random.random() < .25 else float(self.np_random.uniform(1.,20.))\n        self.reset_battery = self.battery\n        map_rng = np.random.default_rng(c.map_seed)"
assert SRC.count(old_reset) == 1
SRC = SRC.replace(old_reset, new_reset, 1)
old_step = "        a = int(action)\n        c = self.config\n        discharge_factor = c.low_battery_multiplier"
new_step = "        a = int(action)\n        c = self.config\n        if (c.charge_explore_probability > 0 and self.pos == self.dock\n                and self.battery <= .2*c.capacity\n                and self.np_random.random() < c.charge_explore_probability):\n            a = 5\n        discharge_factor = c.low_battery_multiplier"
assert SRC.count(old_step) == 1
SRC = SRC.replace(old_step, new_step, 1)
# Evaluation must never use the training-only low-battery curriculum/forced charge.
SRC = SRC.replace("'replay_probability':0.}", "'replay_probability':0., 'charging_curriculum':False, 'charge_explore_probability':0.}")
SOURCE_HASH = hashlib.sha256(SRC.encode()).hexdigest()
PARENT = next((ROOT / 'logs' / 'kaggle' / 'alpha_entropy' / 's1-50-local14-alpha40-ent005-s2').rglob('parent_model.zip'))
PARENT_B64 = base64.b64encode(PARENT.read_bytes()).decode()
PACKED = base64.b64encode(zlib.compress(SRC.encode(), 9)).decode()
BASE_CFG = json.loads((BASE / 'task.json').read_text())

jobs = [
    ('curry08', .8, 'chevin77'),
    ('curry05', .5, 'chevin77'),
    ('curry02', .2, 'moochy'),
]
records=[]
for tag, prob, owner in jobs:
    slug=f's1-50-a40-e005-charge-{tag}'
    dest=ROOT/'kaggle'/slug;dest.mkdir(exist_ok=True)
    cfg=dict(BASE_CFG, charging_curriculum=True, charge_explore_probability=prob,
             replay_probability=0, charge_gain=[10.,10.], away_charge_penalty=1.)
    args=['--config','/kaggle/working/task.json','--seed','2','--timesteps','2000000','--reward-scale','.01',
          '--gamma','.995','--gae-lambda','.995','--rollout-steps','1024','--ent-coef','.005',
          '--final-ent-coef','.005','--learning-rate','3e-6','--final-learning-rate','3e-7','--clip-range','.05',
          '--eval-freq','250000','--checkpoint-freq','250000','--n-envs','8','--threads','1','--run-name',slug,
          '--output-root','/kaggle/working/charge_curriculum','--grid','50','--horizon','10000']
    code="import base64,zlib,subprocess,sys,hashlib\nfrom pathlib import Path\n"
    code+="subprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    code+=f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({PARENT_B64!r}))\n"
    code+=f"Path('/kaggle/working/train.py').write_bytes(zlib.decompress(base64.b64decode({PACKED!r})))\n"
    code+=f"assert hashlib.sha256(Path('/kaggle/working/train.py').read_bytes()).hexdigest()=={SOURCE_HASH!r}\n"
    code+=f"Path('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\n"
    code+=f"subprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
    nb=dict(cells=[dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(True))],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5)
    meta=dict(id=f'{owner}/{slug}',title=slug,code_file='run.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=True,dataset_sources=[],competition_sources=[],kernel_sources=[])
    for name,obj in [('run.ipynb',nb),('task.json',cfg),('launch_args.json',args),('kernel-metadata.json',meta)]: (dest/name).write_text(json.dumps(obj,indent=2))
    (dest/'train.py').write_text(SRC)
    records.append(dict(id=meta['id'],slug=slug,owner=owner,charge_explore_probability=prob,charging_curriculum=True,charge_gain=10,away_charge_penalty=1,rollout=1024,alpha=40,entropy=.005,source_sha256=SOURCE_HASH,parent_sha256=hashlib.sha256(PARENT.read_bytes()).hexdigest()))
(ROOT/'reports'/'charge_curriculum').mkdir(exist_ok=True)
(ROOT/'reports'/'charge_curriculum'/'batch.json').write_text(json.dumps(records,indent=2))
print(json.dumps(records,indent=2))
