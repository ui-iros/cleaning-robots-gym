import json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
base = ROOT / 'kaggle' / 's1-50-local14-alpha40-ent005-s2'
slug = 's1-50-local14-alpha40-ent005-rollout1024-s2'
dest = ROOT / 'kaggle' / slug
dest.mkdir(exist_ok=True)
nb = json.loads((base / 'run.ipynb').read_text())
cell = ''.join(nb['cells'][0]['source'])
cell = cell.replace("'--rollout-steps', '256'", "'--rollout-steps', '1024'")
cell = cell.replace("'--run-name', 's1-50-local14-alpha40-ent005-s2'", f"'--run-name', '{slug}'")
nb['cells'][0]['source'] = cell.splitlines(True)
meta = json.loads((base / 'kernel-metadata.json').read_text())
meta.update(id='chevin77/' + slug, title=slug)
for name, obj in [('run.ipynb', nb), ('task.json', json.loads((base/'task.json').read_text())),
                  ('launch_args.json', json.loads((base/'launch_args.json').read_text())),
                  ('kernel-metadata.json', meta)]:
    (dest / name).write_text(json.dumps(obj, indent=2))
(dest / 'train.py').write_text((base / 'train.py').read_text())
print(meta['id'], 'task_write=', "Path('/kaggle/working/task.json').write_text" in cell,
      'rollout1024=', "'--rollout-steps', '1024'" in cell)
