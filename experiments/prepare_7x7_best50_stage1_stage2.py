"""Prepare nine Kaggle notebooks for the 7x7 transfer experiments.

Five static Stage 1 runs use the best 50x50 PPO source/config and a 7x7
environment contract (horizon 2,000 and benchmark-scale battery costs). Four
dynamic Stage 2 runs use the same PPO update settings, with the existing mild
stochastic-energy contract and horizon 2,000.
"""
import base64, hashlib, json, zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE50 = ROOT / 'kaggle/s1-50-local14-alpha40-ent005-rollout1024-s2'
PARENT = next((ROOT / 'logs/kaggle/alpha_entropy/s1-50-local14-alpha40-ent005-s2').rglob('parent_model.zip'))
STATIC_SRC = (BASE50 / 'train.py').read_text(encoding='utf-8')
STATIC_HASH = hashlib.sha256(STATIC_SRC.encode()).hexdigest()
PARENT_BYTES = base64.b64encode(PARENT.read_bytes()).decode()
PARENT_HASH = hashlib.sha256(PARENT.read_bytes()).hexdigest()
BASE_CFG = json.loads((BASE50 / 'task.json').read_text(encoding='utf-8'))

# Keep the environment meaningful at 7x7: the tiny 50x50 costs would make
# battery irrelevant on a short 7x7 episode. These are the existing 7x7
# benchmark-scale deterministic battery costs, with the 50x50 reward settings.
STATIC_CFG = dict(BASE_CFG)
STATIC_CFG.update({
    'grid_size': 7, 'max_steps': 2000,
    'move_energy': [1.0, 1.0], 'clean_energy': [2.0, 2.0],
    'stay_energy': [0.1, 0.1], 'charge_gain': [5.0, 5.0],
    'move_cost': 0.05, 'alpha_global': 40,
    'reward_mode': 'remaining', 'observation_mode': 'local',
})

def notebook(cells, owner, slug, title):
    dest = ROOT / 'kaggle' / slug
    dest.mkdir(exist_ok=True)
    nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python')), nbformat=4, nbformat_minor=5)
    # Kaggle requires the metadata title to resolve to the requested slug.
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.ipynb', language='python', kernel_type='notebook', is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True, dataset_sources=[], competition_sources=[], kernel_sources=[])
    (dest / 'run.ipynb').write_text(json.dumps(nb, indent=2), encoding='utf-8')
    (dest / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return dict(id=meta['id'], slug=slug, owner=owner)

records = []
for seed in range(5):
    owner = 'chevin77' if seed <= 2 else 'moochy'
    slug = f's1-7-best50-transfer-seed{seed}'
    args = ['--config', '/kaggle/working/task.json', '--seed', str(seed), '--timesteps', '2000000', '--reward-scale', '.01', '--gamma', '.995', '--gae-lambda', '.995', '--rollout-steps', '1024', '--ent-coef', '.005', '--final-ent-coef', '.005', '--learning-rate', '3e-6', '--final-learning-rate', '3e-7', '--clip-range', '.05', '--eval-freq', '100000', '--checkpoint-freq', '250000', '--n-envs', '8', '--threads', '1', '--run-name', slug, '--output-root', '/kaggle/working/stage1_best50_transfer', '--grid', '7', '--horizon', '2000']
    code = "import base64,zlib,subprocess,sys,hashlib\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    code += f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({PARENT_BYTES!r}))\nPath('/kaggle/working/train.py').write_bytes(zlib.decompress(base64.b64decode({base64.b64encode(zlib.compress(STATIC_SRC.encode(),9)).decode()!r})))\nassert hashlib.sha256(Path('/kaggle/working/train.py').read_bytes()).hexdigest()=={STATIC_HASH!r}\nPath('/kaggle/working/task.json').write_text({json.dumps(STATIC_CFG)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
    cells = [dict(cell_type='markdown', metadata={}, source=[f'# Stage 1 7x7 transfer, seed {seed}\n', 'Best 50x50 PPO update settings; 7x7 horizon and battery costs.\n']), dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=code.splitlines(True))]
    rec = notebook(cells, owner, slug, f'Stage1 7x7 Best50 Transfer Seed{seed}')
    rec.update(stage='stage1', seed=seed, alpha_global=40, entropy=.005, rollout=1024, horizon=2000, timesteps=2000000, parent_sha256=PARENT_HASH, source_sha256=STATIC_HASH)
    (ROOT / 'kaggle' / slug / 'task.json').write_text(json.dumps(STATIC_CFG, indent=2), encoding='utf-8')
    (ROOT / 'kaggle' / slug / 'launch_args.json').write_text(json.dumps(args, indent=2), encoding='utf-8')
    (ROOT / 'kaggle' / slug / 'train.py').write_text(STATIC_SRC, encoding='utf-8')
    records.append(rec)

# Patch the existing Stage 2 source to use the validated Stage 1 PPO update
# regime. The environment remains dynamic/stochastic and uses energy-mild.
DYNAMIC_SRC = (ROOT / 'kaggle_stage2_current.py').read_text(encoding='utf-8')
old = """    model = PPO('MlpPolicy', env, seed=args.seed, device='cpu', verbose=0,\n                n_steps=256, batch_size=256, n_epochs=4, learning_rate=schedule,\n                gamma=.995, gae_lambda=.95, ent_coef=args.ent_coef,\n                clip_range=.1, max_grad_norm=.5, target_kl=.01,"""
new = """    model = PPO('MlpPolicy', env, seed=args.seed, device='cpu', verbose=0,\n                n_steps=1024, batch_size=256, n_epochs=1, learning_rate=schedule,\n                gamma=.995, gae_lambda=.995, ent_coef=args.ent_coef,\n                clip_range=.05, max_grad_norm=.5, target_kl=.01, vf_coef=.05,"""
if old not in DYNAMIC_SRC:
    raise RuntimeError('Stage 2 PPO block changed; refusing to prepare a silent variant')
DYNAMIC_SRC = DYNAMIC_SRC.replace(old, new)
DYNAMIC_SRC = DYNAMIC_SRC.replace('alpha_global: float = 20.', 'alpha_global: float = 40.')
DYNAMIC_SRC = DYNAMIC_SRC.replace("p.add_argument('--ent-coef', type=float, default=.03)", "p.add_argument('--ent-coef', type=float, default=.005)")
DYNAMIC_SRC = DYNAMIC_SRC.replace("p.add_argument('--final-ent-coef', type=float,\n                   help='Final entropy coefficient; omitted keeps entropy constant')", "p.add_argument('--final-ent-coef', type=float,\n                   help='Final entropy coefficient; omitted keeps entropy constant')\n    p.add_argument('--reward-scale', type=float, default=.01)")
DYNAMIC_SRC = DYNAMIC_SRC.replace("env = DummyVecEnv([lambda: Monitor(StandaloneCleaningRobotEnv(config))\n                       for _ in range(args.n_envs)])", "env = DummyVecEnv([lambda: ScaleTrainingReward(Monitor(StandaloneCleaningRobotEnv(config)), args.reward_scale)\n                       for _ in range(args.n_envs)])")
if 'class ScaleTrainingReward' not in DYNAMIC_SRC:
    marker = '\ndef run(args):\n'
    wrapper = "\nclass ScaleTrainingReward(gym.RewardWrapper):\n    def __init__(self, env, scale):\n        super().__init__(env)\n        self.scale = scale\n    def reward(self, reward):\n        return self.scale * reward\n"
    DYNAMIC_SRC = DYNAMIC_SRC.replace(marker, wrapper + marker, 1)
DYNAMIC_HASH = hashlib.sha256(DYNAMIC_SRC.encode()).hexdigest()

for seed in range(4):
    # Keep the main account at five concurrent CPU sessions; Stage 2 seed 2
    # is assigned to the second account so all nine slots can run.
    owner = 'chevin77' if seed <= 1 else 'moochy'
    slug = f's2-7-best50-energy-mild-seed{seed}'
    run_name = f'map2026_seed{seed}_h2000_best50ppo_energy_mild'
    args = ['--grid', '7', '--seed', str(seed), '--map-seed', '2026', '--move-success', '.90', '--spawn-probability', '.01', '--dirt-increment-max', '.05', '--dynamics-level', 'energy-mild', '--horizon', '2000', '--timesteps', '10000000', '--n-envs', '8', '--threads', '1', '--validation-episodes', '32', '--eval-episodes', '100', '--stay-cost', '1.0', '--blocked-move-penalty', '0.5', '--away-charge-penalty', '2', '--ent-coef', '.005', '--final-ent-coef', '.005', '--learning-rate', '3e-6', '--final-learning-rate', '3e-7', '--reward-scale', '.01', '--reward-mode', 'remaining', '--run-name', run_name, '--output-root', '/kaggle/working/stage2_best50']
    source_b64 = base64.b64encode(zlib.compress(DYNAMIC_SRC.encode(), 9)).decode()
    code = "import base64,zlib,subprocess,sys,hashlib\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    code += f"Path('/kaggle/working/kaggle_stage2_best50.py').write_bytes(zlib.decompress(base64.b64decode({source_b64!r})))\nassert hashlib.sha256(Path('/kaggle/working/kaggle_stage2_best50.py').read_bytes()).hexdigest()=={DYNAMIC_HASH!r}\nsubprocess.run([sys.executable,'-u','/kaggle/working/kaggle_stage2_best50.py']+{args!r},check=True)\n"
    cells = [dict(cell_type='markdown', metadata={}, source=[f'# Stage 2 7x7 best50 PPO transfer settings, seed {seed}\n', 'Dynamic energy-mild task; horizon 2,000; no static-task warm start.\n']), dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=code.splitlines(True))]
    rec = notebook(cells, owner, slug, f'Stage2 7x7 Best50 PPO Seed{seed}')
    rec.update(stage='stage2', seed=seed, alpha_global=40, entropy=.005, rollout=1024, horizon=2000, timesteps=10000000, source_sha256=DYNAMIC_HASH)
    (ROOT / 'kaggle' / slug / 'launch_args.json').write_text(json.dumps(args, indent=2), encoding='utf-8')
    (ROOT / 'kaggle' / slug / 'train.py').write_text(DYNAMIC_SRC, encoding='utf-8')
    records.append(rec)

report = ROOT / 'reports' / '7x7_best50_transfer'
report.mkdir(exist_ok=True)
(report / 'batch.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
print(json.dumps(records, indent=2))
