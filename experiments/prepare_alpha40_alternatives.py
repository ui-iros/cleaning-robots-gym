import base64, hashlib, json, zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
base = ROOT / 'kaggle' / 's1-50-local14-alpha40-ent005-s2'
actor_base = ROOT / 'kaggle' / 's1-50-ent001-actorlr-slow-s2'
parent = next((ROOT / 'logs' / 'kaggle' / 'alpha_entropy' / 's1-50-local14-alpha40-ent005-s2').rglob('parent_model.zip'))
task = json.loads((base / 'task.json').read_text())

def make(slug, source, cfg, args, owner='chevin77'):
    dest = ROOT / 'kaggle' / slug
    dest.mkdir(exist_ok=True)
    digest = hashlib.sha256(source.encode()).hexdigest()
    payload = base64.b64encode(parent.read_bytes()).decode()
    packed = base64.b64encode(zlib.compress(source.encode(), 9)).decode()
    code = "import base64,zlib,subprocess,sys,hashlib\nfrom pathlib import Path\n"
    code += "subprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    code += f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({payload!r}))\n"
    code += f"Path('/kaggle/working/train.py').write_bytes(zlib.decompress(base64.b64decode({packed!r})))\n"
    code += f"assert hashlib.sha256(Path('/kaggle/working/train.py').read_bytes()).hexdigest()=={digest!r}\n"
    code += f"Path('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\n"
    code += f"subprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
    nb = dict(cells=[dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=code.splitlines(True))],
              metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3')),
              nbformat=4, nbformat_minor=5)
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.ipynb', language='python',
                kernel_type='notebook', is_private=True, enable_gpu=False, enable_tpu=False,
                enable_internet=True, dataset_sources=[], competition_sources=[], kernel_sources=[])
    for name, obj in [('run.ipynb', nb), ('task.json', cfg), ('launch_args.json', args), ('kernel-metadata.json', meta)]:
        (dest / name).write_text(json.dumps(obj, indent=2))
    (dest / 'train.py').write_text(source)
    print(slug, 'sha', digest, 'alpha', cfg['alpha_global'], 'replay', cfg['replay_probability'], 'reward_scale', args[args.index('--reward-scale')+1])

common = dict(task, alpha_global=40, replay_probability=0)
src = (base / 'train.py').read_text()
for slug, cfg, scale in [
    ('s1-50-local14-alpha40-ent005-replay005-s2', dict(common, replay_probability=.05), '.01'),
    ('s1-50-local14-alpha40-ent005-scale005-s2', dict(common), '.05'),
]:
    args=['--config','/kaggle/working/task.json','--seed','2','--timesteps','2000000','--reward-scale',scale,
          '--gamma','.995','--gae-lambda','.995','--rollout-steps','256','--ent-coef','.005','--final-ent-coef','.005',
          '--learning-rate','3e-6','--final-learning-rate','3e-7','--clip-range','.05','--eval-freq','250000',
          '--checkpoint-freq','250000','--n-envs','8','--threads','1','--run-name',slug,
          '--output-root','/kaggle/working/alternatives','--grid','50','--horizon','10000']
    make(slug, src, cfg, args)

actor_src = (actor_base / 'train.py').read_text()
actor_cfg = dict(common)
actor_slug = 's1-50-local14-alpha40-ent005-actorlr1e5-s2'
actor_args=['--config','/kaggle/working/task.json','--seed','2','--timesteps','2000000','--reward-scale','.01',
            '--gamma','.995','--gae-lambda','.995','--rollout-steps','256','--ent-coef','.005','--final-ent-coef','.005',
            '--learning-rate','3e-6','--final-learning-rate','3e-7','--clip-range','.05','--eval-freq','250000',
            '--checkpoint-freq','250000','--n-envs','8','--threads','1','--run-name',actor_slug,
            '--output-root','/kaggle/working/alternatives','--actor-learning-rate','1e-5','--actor-final-learning-rate','1e-6']
make(actor_slug, actor_src, actor_cfg, actor_args)
