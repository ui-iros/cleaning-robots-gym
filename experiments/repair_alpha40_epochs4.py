import base64, hashlib, json, re, zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
base = ROOT / 'kaggle' / 's1-50-local14-alpha40-ent005-s2'
slug = 's1-50-local14-alpha40-ent005-epochs4-s2'
dest = ROOT / 'kaggle' / slug
src = (dest / 'train.py').read_text()
packed = base64.b64encode(zlib.compress(src.encode(), 9)).decode()
digest = hashlib.sha256(src.encode()).hexdigest()
nb = json.loads((base / 'run.ipynb').read_text())
cell = ''.join(nb['cells'][0]['source'])
cell = re.sub(r"(Path\('/kaggle/working/train\.py'\)\.write_bytes\(zlib\.decompress\(base64\.b64decode\(')[^']+('\)\)\))", r"\g<1>" + packed + r"\g<2>", cell, count=1)
cell = re.sub(r"assert hashlib\.sha256\(Path\('/kaggle/working/train\.py'\)\.read_bytes\(\)\)\.hexdigest\(\)=='[^']+'", "assert hashlib.sha256(Path('/kaggle/working/train.py').read_bytes()).hexdigest()==" + repr(digest), cell, count=1)
cell = cell.replace("'--run-name', 's1-50-local14-alpha40-ent005-s2'", f"'--run-name', '{slug}'")
cell = cell.replace("'--ent-coef', '.005', '--final-ent-coef', '.005'", "'--ent-coef', '.005', '--final-ent-coef', '.005', '--n-epochs', '4'")
nb['cells'][0]['source'] = cell.splitlines(True)
meta = json.loads((base / 'kernel-metadata.json').read_text())
meta.update(id='chevin77/' + slug, title=slug)
(dest / 'run.ipynb').write_text(json.dumps(nb, indent=2))
(dest / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
print('repaired', meta['id'], 'task_write=', "Path('/kaggle/working/task.json').write_text" in cell,
      'parent_write=', "Path('/kaggle/working/parent_model.zip').write_bytes" in cell)
