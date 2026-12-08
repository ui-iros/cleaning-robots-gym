import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
base = ROOT / 'kaggle' / 's1-50-local14-alpha40-s2'
slug = 's1-50-local14-alpha40-ent005-s2'
dest = ROOT / 'kaggle' / slug
dest.mkdir(exist_ok=True)
nb = json.loads((base / 'run.ipynb').read_text())
src = ''.join(nb['cells'][0]['source'])
src = src.replace("'--ent-coef', '.01', '--final-ent-coef', '.01'", "'--ent-coef', '.005', '--final-ent-coef', '.005'")
src = src.replace("'--run-name', 's1-50-local14-alpha40-s2'", f"'--run-name', '{slug}'")
nb['cells'][0]['source'] = src.splitlines(True)
meta = json.loads((base / 'kernel-metadata.json').read_text())
meta.update(id='chevin77/' + slug, title=slug)
for name, obj in [('run.ipynb', nb), ('task.json', json.loads((base/'task.json').read_text())),
                  ('launch_args.json', json.loads((base/'launch_args.json').read_text())),
                  ('kernel-metadata.json', meta)]:
    (dest / name).write_text(json.dumps(obj, indent=2))
(dest / 'train.py').write_text((base / 'train.py').read_text())
print(meta['id'])
