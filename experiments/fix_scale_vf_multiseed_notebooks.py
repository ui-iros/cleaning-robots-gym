import json,re
from pathlib import Path
root=Path(__file__).resolve().parent
jobs=json.loads((root/'reports/scale_vf/multiseed_batch.json').read_text())
for job in jobs:
    dest=Path(job['directory']);seed=str(job['seed']);slug=job['id'].split('/')[1]
    nb=json.loads((dest/'run.ipynb').read_text())
    src=''.join(nb['cells'][0]['source'])
    src=src.replace("'--seed', '1'",f"'--seed', '{seed}'")
    src=src.replace("'--run-name', 's1-50-scale0p01-vf0p05-s1'",f"'--run-name', '{slug}'")
    assert f"'--seed', '{seed}'" in src and f"'--run-name', '{slug}'" in src
    nb['cells'][0]['source']=src.splitlines(True)
    (dest/'run.ipynb').write_text(json.dumps(nb,indent=2))
    print(slug,seed)
