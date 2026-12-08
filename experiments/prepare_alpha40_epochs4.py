import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
base = ROOT / 'kaggle' / 's1-50-local14-alpha40-ent005-s2'
slug = 's1-50-local14-alpha40-ent005-epochs4-s2'
dest = ROOT / 'kaggle' / slug
dest.mkdir(exist_ok=True)
src = (base / 'train.py').read_text()
src = src.replace('n_steps=args.rollout_steps, batch_size=256, n_epochs=1, learning_rate=schedule,',
                  'n_steps=args.rollout_steps, batch_size=256, n_epochs=args.n_epochs, learning_rate=schedule,')
needle = "    p.add_argument('--rollout-steps', type=int, default=256)"
assert needle in src
src = src.replace(needle, needle + "\n    p.add_argument('--n-epochs', type=int, default=1)", 1)
src = src.replace("    if not 0 < args.clip_range < 1:", "    if args.n_epochs < 1 or not 0 < args.clip_range < 1:", 1)
nb = json.loads((base / 'run.ipynb').read_text())
embedded = ''.join(nb['cells'][0]['source'])
old_payload = "Path('/kaggle/working/train.py').write_bytes(zlib.decompress(base64.b64decode("
# Replace compressed source and its digest by rebuilding the notebook cell from the known template.
import base64, hashlib, zlib
packed = base64.b64encode(zlib.compress(src.encode(), 9)).decode()
digest = hashlib.sha256(src.encode()).hexdigest()
start = embedded.index("Path('/kaggle/working/train.py').write_bytes")
end = embedded.index("subprocess.run([sys.executable,'-u','/kaggle/working/train.py']", start)
prefix = embedded[:start]
suffix = embedded[end:]
import re
replacement = f"Path('/kaggle/working/train.py').write_bytes(zlib.decompress(base64.b64decode({packed!r})))\nassert hashlib.sha256(Path('/kaggle/working/train.py').read_bytes()).hexdigest()=={digest!r}\n"
embedded = prefix + replacement + suffix
embedded = embedded.replace("'--run-name', 's1-50-local14-alpha40-ent005-s2'", f"'--run-name', '{slug}'")
embedded = embedded.replace("'--ent-coef', '.005', '--final-ent-coef', '.005'", "'--ent-coef', '.005', '--final-ent-coef', '.005', '--n-epochs', '4'")
nb['cells'][0]['source'] = embedded.splitlines(True)
meta = json.loads((base / 'kernel-metadata.json').read_text())
meta.update(id='chevin77/' + slug, title=slug)
for name, obj in [('run.ipynb', nb), ('task.json', json.loads((base/'task.json').read_text())),
                  ('launch_args.json', json.loads((base/'launch_args.json').read_text())),
                  ('kernel-metadata.json', meta)]:
    (dest / name).write_text(json.dumps(obj, indent=2))
(dest / 'train.py').write_text(src)
print(meta['id'])
