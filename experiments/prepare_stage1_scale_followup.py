"""Stage 1 seed-0 discharge controls and one-factor scale diagnostics."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
base = ROOT / 'logs/final_runs/latest/static_7x7/seed_0'
base_cfg = json.loads((base/'manifest.json').read_text())['config']
source = (base/'source_snapshot.py').read_text()
source = source.replace('not in (3,4,7)', 'not in (3,4,7,50)').replace('choices=[3,4,7]', 'choices=[3,4,7,50]')
source = source.replace('    map_seed: int', '    low_battery_threshold: float = 0.2\n    low_battery_multiplier: float = 1.0\n    map_seed: int', 1)
source = source.replace('        before = sum(self.dirt.values())', '        discharge_factor = c.low_battery_multiplier if self.battery <= c.low_battery_threshold*c.capacity else 1.0\n        before = sum(self.dirt.values())', 1)
for kind in ('move', 'clean', 'stay'):
    old = f'self.battery-float(c.{kind}_energy[0])'
    assert source.count(old) == 1
    source = source.replace(old, f'self.battery-discharge_factor*float(c.{kind}_energy[0])')
# Shared-horizon evaluation prevents a shorter training horizon from appearing
# better solely because evaluation stops sooner. No extra optimization is done.
source = source.replace("        plot_history(out, args.mean_window)", "        plot_history(out, args.mean_window)\n        if config.grid_size == 50:\n            common_config = TaskConfig(**{**asdict(config), 'max_steps': 10000})\n            common_metrics, common_rows = evaluate_model(model, common_config, [2026])\n            write_json(out/'common_h10000_eval.json', common_metrics)\n            save_rows(out/'common_h10000_eval.csv', common_rows)")
compile(source, 'followup_source', 'exec')
jobs = [(7,500,20,m,'chevin77') for m in (1.,1.5,2.,3.)]
jobs += [(50,10000,a,1.,'moochy') for a in (60,200,1160)]
jobs += [(50,h,20,1.,'moochy') for h in (6000,20000)]
records = []
for grid,horizon,alpha,multiplier,owner in jobs:
    slug = f's1-{grid}x{grid}-a{alpha}-h{horizon}-d{str(multiplier).replace(".","p")}-s0-10m'
    cfg = dict(base_cfg, grid_size=grid, max_steps=horizon, alpha_global=alpha,
               low_battery_threshold=.2,low_battery_multiplier=multiplier)
    if grid == 50:
        for kind in ('move','clean','stay'):
            cfg[kind+'_energy'] = [v*.01 for v in cfg[kind+'_energy']]
    args=['--grid',str(grid),'--seed','0','--horizon',str(horizon),'--timesteps','10000000',
          '--config','/kaggle/working/task.json','--reward-scale','0.01','--gae-lambda','0.995',
          '--ent-coef','0.03','--final-ent-coef','0.003','--learning-rate','0.0001',
          '--final-learning-rate','0.000001','--eval-freq','1000000' if grid==50 else '50000',
          '--run-name',slug,'--output-root','/kaggle/working/stage1_scale_followup']
    folder=ROOT/'kaggle'/slug
    folder.mkdir(exist_ok=False)
    code="import subprocess,sys\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    code+=f"Path('/kaggle/working/train.py').write_text({source!r})\nPath('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
    nb=dict(cells=[dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(True))],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5)
    meta=dict(id=f'{owner}/{slug}',title=slug,code_file='run.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=True,dataset_sources=[],competition_sources=[],kernel_sources=[])
    for name,obj in [('run.ipynb',nb),('task.json',cfg),('kernel-metadata.json',meta)]:
        (folder/name).write_text(json.dumps(obj,indent=2))
    (folder/'train.py').write_text(source)
    records.append(dict(id=meta['id'],grid=grid,horizon=horizon,alpha=alpha,multiplier=multiplier,seed=0,scale=.01,budget=10000000))
out=ROOT/'reports/stage1_scale_followup'
out.mkdir(parents=True,exist_ok=True)
(out/'batch.json').write_text(json.dumps(records,indent=2))
print(json.dumps(records,indent=2))
