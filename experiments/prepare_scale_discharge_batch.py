"""Build seed-controlled grid-scale and low-battery stress pilots."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
jobs = []
for stage in (1, 2):
    jobs.append((stage, 50, 0, 1.0))
for multiplier in (1.0, 1.5, 2.0, 3.0):
    for seed in (0, 1):
        jobs.append((2, 7, seed, multiplier))

for index, (stage, grid, seed, multiplier) in enumerate(jobs):
    group = 'static_7x7' if stage == 1 else 'dynamic_7x7'
    base = ROOT / 'logs/final_runs/latest' / group / 'seed_0'
    manifest = json.loads((base / 'manifest.json').read_text())
    cfg = manifest['config'].copy()
    source = (base / 'source_snapshot.py').read_text()
    source = source.replace('not in (3,4,7)', 'not in (3,4,7,50)').replace('not in (4,7)', 'not in (4,7,50)')
    source = source.replace('choices=[3,4,7]', 'choices=[3,4,7,50]').replace('choices=[4,7]', 'choices=[4,7,50]')
    if stage == 2:
        source = source.replace('    map_seed: int', '    low_battery_threshold: float = 0.2\n    low_battery_multiplier: float = 1.0\n    map_seed: int', 1)
        source = source.replace('        before = sum(self.dirt.values())', '        discharge_factor = c.low_battery_multiplier if self.battery <= c.low_battery_threshold*c.capacity else 1.0\n        before = sum(self.dirt.values())', 1)
        for kind in ('move', 'clean', 'stay'):
            old = f'self.battery-float(self.np_random.uniform(*c.{kind}_energy))'
            assert old in source
            source = source.replace(old, f'self.battery-discharge_factor*float(self.np_random.uniform(*c.{kind}_energy))')
        cfg.update(low_battery_threshold=0.2, low_battery_multiplier=multiplier)
    cfg['grid_size'] = grid
    cfg['max_steps'] = 10000 if grid == 50 else 500
    if grid == 50:
        for kind in ('move', 'clean', 'stay'):
            cfg[f'{kind}_energy'] = [v*0.01 for v in cfg[f'{kind}_energy']]
        if stage == 2:
            cfg['dirt_spawn_probability'] = 0.01*43/2494
    slug = f's{stage}-{grid}x{grid}-discharge{str(multiplier).replace(".", "p")}-s{seed}-10m'
    owner = 'chevin77' if index < 5 else 'moochy'
    folder = ROOT / 'kaggle' / slug
    folder.mkdir(exist_ok=False)
    args = ['--grid', str(grid), '--seed', str(seed), '--horizon', str(cfg['max_steps']), '--timesteps', '10000000', '--config', '/kaggle/working/task.json', '--ent-coef', '0.03', '--final-ent-coef', '0.003', '--learning-rate', '0.0001', '--final-learning-rate', '0.000001', '--eval-freq', '1000000' if grid == 50 else '50000', '--run-name', slug, '--output-root', '/kaggle/working/scale_discharge']
    if stage == 1:
        args += ['--reward-scale', '0.01', '--gae-lambda', '0.995']
    elif grid == 50:
        args += ['--validation-episodes', '4', '--eval-episodes', '20']
    compile(source, slug, 'exec')
    code = 'import subprocess, sys\nfrom pathlib import Path\n'
    code += "subprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    code += f"Path('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nPath('/kaggle/working/train.py').write_text({source!r})\n"
    code += f"subprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
    notebook = dict(cells=[dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(True))],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5)
    (folder/'run.ipynb').write_text(json.dumps(notebook))
    (folder/'task.json').write_text(json.dumps(cfg,indent=2))
    (folder/'train.py').write_text(source)
    meta = dict(id=f'{owner}/{slug}',title=slug,code_file='run.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=True,dataset_sources=[],competition_sources=[],kernel_sources=[])
    (folder/'kernel-metadata.json').write_text(json.dumps(meta))
    print(meta['id'], flush=True)
