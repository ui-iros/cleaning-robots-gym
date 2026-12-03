"""Prepare matched horizon tests and diagnose saved policies without retraining."""
import json
from pathlib import Path
import numpy as np
import torch
from trace_last_policy import load_source, load_actor

ROOT = Path(__file__).resolve().parent
torch.set_num_threads(1)
template = json.loads((ROOT/'kaggle/s1-7x7-refine-gae0995-seed0-10m/run.ipynb').read_text(encoding='utf-8-sig'))
for seed in (1, 3):
    for horizon in (500, 1000):
        slug = f's1-7x7-gae0995-h{horizon}-seed{seed}-10m'
        nb = json.loads(json.dumps(template))
        for cell in nb['cells']:
            if cell['cell_type'] == 'code':
                code = ''.join(cell['source']).replace("'--seed', '0'", f"'--seed', '{seed}'").replace("'--horizon', '2000'", f"'--horizon', '{horizon}'").replace('s1-7x7-refine-gae0995-seed0-10m', slug)
                assert f"'--horizon', '{horizon}'" in code
                compile(code, slug, 'exec')
                cell['source'] = code.splitlines(True)
        out = ROOT/'kaggle'/slug
        out.mkdir(exist_ok=True)
        (out/'run.ipynb').write_text(json.dumps(nb), encoding='utf-8')
        meta = json.loads((ROOT/'kaggle/s1-7x7-refine-gae0995-seed0-10m/kernel-metadata.json').read_text())
        meta.update(id='chevin77/'+slug, title=slug.replace('-', ' '))
        (out/'kernel-metadata.json').write_text(json.dumps(meta), encoding='utf-8')

records = []
for seed in (1, 3):
    folder = next((ROOT/f'logs/kaggle/gae0995_7x7_multiseed/seed{seed}').rglob('manifest.json')).parent
    module = load_source(folder/'source_snapshot.py')
    config = module.TaskConfig(**json.loads((folder/'manifest.json').read_text())['config'])
    predict = load_actor(folder/'last_model.zip')
    for mode, count in [('argmax', 1), ('sampled', 30)]:
        for episode in range(count):
            env = module.StandaloneCleaningRobotEnv(config)
            obs, _ = env.reset(seed=config.map_seed)
            rng = np.random.default_rng(10000+episode)
            first_clean = None
            row = dict(seed=seed, mode=mode, episode=episode, depletion_before=0, depletion_after=0, blocked_before=0, blocked_after=0)
            for step in range(config.max_steps):
                action, probs = predict(obs)
                if mode == 'sampled':
                    p = probs.astype(float); p /= p.sum()
                    action = int(rng.choice(len(p), p=p))
                suffix = 'after' if first_clean is not None else 'before'
                obs, reward, terminated, truncated, info = env.step(action)
                row['depletion_'+suffix] += int(info['battery_depleted'])
                row['blocked_'+suffix] += int(info['blocked'])
                if first_clean is None and sum(env.dirt.values()) == 0:
                    first_clean = step+1
            row.update(first_clean=first_clean, remaining=sum(env.dirt.values()))
            records.append(row)
        subset = [r for r in records if r['seed']==seed and r['mode']==mode]
        print(seed, mode, 'clean', sum(r['remaining']==0 for r in subset), '/', count,
              'safe', sum(r['remaining']==0 and r['depletion_before']+r['depletion_after']==0 for r in subset),
              'mean_dirt', np.mean([r['remaining'] for r in subset]), flush=True)
out = ROOT/'logs/kaggle/gae0995_7x7_multiseed/sampling_diagnostic.json'
out.write_text(json.dumps(records, indent=2))
