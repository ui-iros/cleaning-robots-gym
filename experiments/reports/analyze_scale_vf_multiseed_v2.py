"""Analyze only explicitly downloaded Kaggle v2 outputs; reject seed mismatches."""
import csv
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/scale_vf_multiseed_v2'
OUT.mkdir(exist_ok=True)
rows = []
for seed in (2, 3, 4):
    base = ROOT / f'logs/kaggle/scale_vf_multiseed_v2/s{seed}'
    folder = base / f'scale_vf/50x50/s1-50-scale0p01-vf0p05-s{seed}'
    def read(name):
        return json.loads((folder / name).read_text())
    manifest = read('manifest.json')
    assert manifest['arguments']['seed'] == seed, manifest
    nb = json.loads(next((base / 'notebook').glob('*.ipynb')).read_text())
    source = '\n'.join(''.join(c['source']) for c in nb['cells'])
    assert f"'--seed', '{seed}'" in source
    protocol = read('scale_vf_protocol.json')
    assert protocol['reward_scale'] == .01 and protocol['vf_coef'] == .05
    with (folder / 'policy_eval.csv').open() as f:
        evaluations = list(csv.DictReader(f))
    with (folder / 'critic_diagnostics.csv').open() as f:
        critic = list(csv.DictReader(f))
    gradients = [json.loads(s) for s in (folder / 'gradient.jsonl').read_text().splitlines() if s.strip()]
    best = min((r for r in evaluations if int(r['timesteps']) > 0), key=lambda r: float(r['remaining_dirt']))
    rows.append(dict(seed=seed, version=2, results=read('results.json'),
        protocol=protocol, best_diagnostic=best, evaluations=evaluations,
        trace=read('final_trace_standard_b100.json'), extended=read('final_trace_extended30k_b100.json'),
        critic=critic, gradient=dict(updates=len(gradients),
            mean={k:statistics.mean(r[k] for r in gradients) for k in ('actor_norm','critic_norm','clip_factor')},
            median_clip=statistics.median(r['clip_factor'] for r in gradients)),
        checkpoints=len(list((folder/'checkpoints').glob('checkpoint_*.zip'))),
        parent_sha256=hashlib.sha256((base/'parent_model.zip').read_bytes()).hexdigest()))
assert len({r['parent_sha256'] for r in rows}) == 1
assert rows[0]['parent_sha256'] == '06bbccd55f39de00896ba003689c1328a7b1ee9f6dec2e059f79257337a0a0c7'
for row in rows:
    assert row['checkpoints'] == 8
    assert row['results']['actual_timesteps'] == 2000896
    assert row['trace']['final_dirt'] == row['results']['final_policy']['remaining_dirt']
(OUT/'results_summary.json').write_text(json.dumps(rows,indent=2))
for r in rows:
    print(json.dumps(r,indent=2))
