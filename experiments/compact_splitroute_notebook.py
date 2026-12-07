import base64,json,zlib
from pathlib import Path
p=Path(__file__).resolve().parent/'kaggle/s1-50x50-splitlr-splitroute-s0-5m/run.ipynb'
n=json.loads(p.read_text())
code=''.join(n['cells'][0]['source'])
packed=base64.b64encode(zlib.compress(code.encode())).decode()
n['cells'][0]['source']=['import base64,zlib\n',f'exec(zlib.decompress(base64.b64decode({packed!r})).decode())\n']
p.write_text(json.dumps(n,indent=2))
print('Notebook compressed without changing training code')
