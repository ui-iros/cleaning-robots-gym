import base64, hashlib, json, zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'kaggle' / 's1-50-local14-alpha40-ent005-rollout1024-s2'
SRC = (BASE / 'train.py').read_text()
PARENT = next((ROOT / 'logs' / 'kaggle' / 'alpha_entropy' / 's1-50-local14-alpha40-ent005-s2').rglob('parent_model.zip'))
BASE_CFG = json.loads((BASE / 'task.json').read_text())
SOURCE_HASH = hashlib.sha256(SRC.encode()).hexdigest()
PARENT_B64 = base64.b64encode(PARENT.read_bytes()).decode()
PACKED = base64.b64encode(zlib.compress(SRC.encode(), 9)).decode()

jobs = [
    ('g10-p1-r1024', 10, 1, 1024, 'chevin77'),
    ('g10-p05-r1024', 10, .5, 1024, 'chevin77'),
    ('g10-p0-r1024', 10, 0, 1024, 'chevin77'),
    ('g15-p1-r1024', 15, 1, 1024, 'chevin77'),
    ('g15-p05-r1024', 15, .5, 1024, 'chevin77'),
    ('g10-p1-r2048', 10, 1, 2048, 'moochy'),
    ('g10-p05-r2048', 10, .5, 2048, 'moochy'),
    ('g10-p1-r4096', 10, 1, 4096, 'moochy'),
    ('g15-p0-r2048', 15, 0, 2048, 'moochy'),
]

records = []
for tag, gain, penalty, rollout, owner in jobs:
    slug = f's1-50-a40-e005-c{gain}p{str(penalty).replace(".","p")}r{rollout}'
    dest = ROOT / 'kaggle' / slug
    dest.mkdir(exist_ok=True)
    cfg = dict(BASE_CFG, charge_gain=[float(gain), float(gain)], away_charge_penalty=float(penalty))
    args = ['--config','/kaggle/working/task.json','--seed','2','--timesteps','2000000','--reward-scale','.01',
            '--gamma','.995','--gae-lambda','.995','--rollout-steps',str(rollout),'--ent-coef','.005',
            '--final-ent-coef','.005','--learning-rate','3e-6','--final-learning-rate','3e-7','--clip-range','.05',
            '--eval-freq','250000','--checkpoint-freq','250000','--n-envs','8','--threads','1','--run-name',slug,
            '--output-root','/kaggle/working/charge_factorial','--grid','50','--horizon','10000']
    code = "import base64,zlib,subprocess,sys,hashlib\nfrom pathlib import Path\n"
    code += "subprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    code += f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({PARENT_B64!r}))\n"
    code += f"Path('/kaggle/working/train.py').write_bytes(zlib.decompress(base64.b64decode({PACKED!r})))\n"
    code += f"assert hashlib.sha256(Path('/kaggle/working/train.py').read_bytes()).hexdigest()=={SOURCE_HASH!r}\n"
    code += f"Path('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\n"
    code += f"subprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
    nb = dict(cells=[dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=code.splitlines(True))],
              metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3')),
              nbformat=4, nbformat_minor=5)
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.ipynb', language='python', kernel_type='notebook',
                is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True,
                dataset_sources=[], competition_sources=[], kernel_sources=[])
    for name, obj in [('run.ipynb',nb),('task.json',cfg),('launch_args.json',args),('kernel-metadata.json',meta)]:
        (dest / name).write_text(json.dumps(obj, indent=2))
    (dest / 'train.py').write_text(SRC)
    records.append(dict(slug=slug, id=meta['id'], gain=gain, away_penalty=penalty, rollout=rollout,
                        owner=owner, alpha=cfg['alpha_global'], entropy=.005, source_sha256=SOURCE_HASH,
                        parent_sha256=hashlib.sha256(PARENT.read_bytes()).hexdigest()))
(ROOT / 'reports' / 'charge_rollout_factorial').mkdir(exist_ok=True)
(ROOT / 'reports' / 'charge_rollout_factorial' / 'batch.json').write_text(json.dumps(records, indent=2))
print(json.dumps(records, indent=2))
