import json
from pathlib import Path
root=Path(__file__).resolve().parent;base=root/'kaggle/s2-50x50-discharge1p0-s0-10m';meta=json.loads((base/'kernel-metadata.json').read_text());nb=json.loads((base/'run.ipynb').read_text());cell=''.join(nb['cells'][0]['source']);cfg=json.loads((base/'task.json').read_text())
variants=[('h20k',dict(max_steps=20000),20000000),('nodyn',dict(dirt_increment=[0.,0.],dirt_spawn_probability=0.),10000000),('detmove',dict(movement_success_probability=1.0),10000000)]
for label,changes,steps in variants:
 c={**cfg,**changes};slug=f's2-50x50-{label}-s0';old=json.dumps(cfg);new=json.dumps(c);src=cell.replace(old,new).replace("--horizon', '10000",f"--horizon', '{changes.get('max_steps',10000)}").replace("--timesteps', '10000000",f"--timesteps', '{steps}").replace(old,new).replace('s2-50x50-discharge1p0-s0-10m',slug)
 dest=root/'kaggle'/slug;dest.mkdir(exist_ok=True);outnb=json.loads(json.dumps(nb));outnb['cells'][0]['source']=src.splitlines(True);outmeta=dict(meta);outmeta.update(id='moochy/'+slug,title=slug);(dest/'run.ipynb').write_text(json.dumps(outnb,indent=2));(dest/'kernel-metadata.json').write_text(json.dumps(outmeta,indent=2));(dest/'task.json').write_text(json.dumps(c,indent=2));(root/'reports/stage2_controls').mkdir(exist_ok=True);print(slug)
