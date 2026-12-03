import json
from pathlib import Path

root = Path(__file__).resolve().parent
base = root/'kaggle/s1-7x7-gae0995-h500-seed1-10m'
template = json.loads((base/'run.ipynb').read_text(encoding='utf-8-sig'))
def save(slug, owner, nb):
    folder = root/'kaggle'/slug
    folder.mkdir(exist_ok=True)
    for c in nb['cells']:
        if c['cell_type']=='code': compile(''.join(c['source']), slug, 'exec')
    (folder/'run.ipynb').write_text(json.dumps(nb), encoding='utf-8')
    meta = json.loads((base/'kernel-metadata.json').read_text())
    meta.update(id=f'{owner}/{slug}', title=slug.replace('-', ' '))
    (folder/'kernel-metadata.json').write_text(json.dumps(meta), encoding='utf-8')
for i, seed in enumerate((0,2,4,5,6,7,8,9)):
    slug = f's1-7x7-gae0995-h500-seed{seed}-10m'
    nb = json.loads(json.dumps(template))
    for c in nb['cells']:
        c['source'] = ''.join(c['source']).replace("'--seed', '1'", f"'--seed', '{seed}'").replace('s1-7x7-gae0995-h500-seed1-10m',slug).splitlines(True)
    save(slug, 'chevin77' if i<4 else 'moochy', nb)

source = (root/'kaggle_stage2_current.py').read_text()
source = source.replace('gae_lambda=.95', 'gae_lambda=.995')
source = source.replace('def run(args):', 'class TrainingRewardScale(gym.RewardWrapper):\n    def reward(self, reward):\n        return float(reward)*0.01\n\ndef run(args):')
source = source.replace('lambda: Monitor(StandaloneCleaningRobotEnv(config))', 'lambda: TrainingRewardScale(Monitor(StandaloneCleaningRobotEnv(config)))')
source = source.replace("manifest = dict(schema_version=4,", "manifest = dict(reward_scale=0.01, gae_lambda=0.995, schema_version=4,")
compile(source, 'stage2_snapshot', 'exec')
config = json.loads((root/'logs/final_runs/dynamic_4x4/seed_0/manifest.json').read_text())['config']
config.update(stay_cost=0., blocked_move_penalty=0., move_cost=.005, away_charge_penalty=5.)
for seed, owner in [(0,'chevin77'),(1,'moochy')]:
    slug=f's2-4x4-c1-gae0995-scale001-seed{seed}-5m'
    args=['--grid','4','--seed',str(seed),'--horizon','500','--timesteps','5000000','--config','/kaggle/working/task.json','--reward-mode','remaining','--ent-coef','0.03','--final-ent-coef','0.003','--learning-rate','0.0001','--final-learning-rate','0.000001','--run-name',slug,'--output-root','/kaggle/working/stage2_gae0995']
    code="import subprocess,sys\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    code+=f"Path('/kaggle/working/task.json').write_text({json.dumps(config)!r})\nPath('/kaggle/working/train.py').write_text({source!r})\n"
    code+=f"subprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
    nb=json.loads(json.dumps(template)); nb['cells']=[dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(True))]
    save(slug,owner,nb)
