import json
from pathlib import Path

root = Path(__file__).resolve().parent
template_dir = root / 'kaggle' / 's1-7x7-refine-gae0995-seed0-10m'
template = json.loads((template_dir / 'run.ipynb').read_text(encoding='utf-8'))
code = ''.join(''.join(c.get('source', [])) for c in template['cells'] if c['cell_type'] == 'code')
for seed in range(10):
    slug = f's1-4x4-gae0995-seed{seed}-3m'
    body = code.replace("'--grid', '7'", "'--grid', '4'")
    body = body.replace("'--seed', '0'", f"'--seed', '{seed}'")
    body = body.replace("'--timesteps', '10000000'", "'--timesteps', '3000000'")
    body = body.replace("'--horizon', '2000'", "'--horizon', '500'")
    body = body.replace("'--run-name', 's1-7x7-refine-gae0995-seed0-10m'", f"'--run-name', '{slug}'")
    body = body.replace("'/kaggle/working/stage1_7x7_refine'", "'/kaggle/working/stage1_4x4_gae0995'")
    directory = root / 'kaggle' / slug
    directory.mkdir(parents=True, exist_ok=True)
    nb = dict(nbformat=4, nbformat_minor=5,
              metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3')),
              cells=[dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=body.splitlines(True))])
    (directory / 'run.ipynb').write_text(json.dumps(nb), encoding='utf-8')
    owner = 'chevin77' if seed < 5 else 'moochy'
    remote_slug = slug if seed >= 5 else f's1-4x4-gae-0-995-seed-{seed}-3m'
    metadata = dict(id=f'{owner}/{remote_slug}', title=f'S1 4x4 gae0995 seed{seed} 3m',
                    code_file='run.ipynb', language='python', kernel_type='notebook',
                    is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True,
                    dataset_sources=[], competition_sources=[], kernel_sources=[])
    (directory / 'kernel-metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
