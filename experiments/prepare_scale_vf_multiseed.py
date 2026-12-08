import json
from pathlib import Path
root=Path(__file__).resolve().parent
base=root/'kaggle/s1-50-scale0p01-vf0p05-s1'
jobs=[]
for seed in (2,3,4):
    slug=f's1-50-scale0p01-vf0p05-s{seed}'
    dest=root/'kaggle'/slug
    dest.mkdir(exist_ok=True)
    nb=json.loads((base/'run.ipynb').read_text())
    meta=json.loads((base/'kernel-metadata.json').read_text())
    args=json.loads((base/'launch_args.json').read_text())
    cfg=json.loads((base/'task.json').read_text())
    args[args.index('--seed')+1]=str(seed)
    args[args.index('--run-name')+1]=slug
    meta.update(id='chevin77/'+slug,title=slug)
    for name,obj in [('run.ipynb',nb),('kernel-metadata.json',meta),('launch_args.json',args),('task.json',cfg)]:
        (dest/name).write_text(json.dumps(obj,indent=2))
    (dest/'train.py').write_text((base/'train.py').read_text())
    jobs.append(dict(id=meta['id'],directory=str(dest),seed=seed,reward_scale=.01,vf_coef=.05,parent_sha256='06bbccd55f39de00896ba003689c1328a7b1ee9f6dec2e059f79257337a0a0c7',timesteps=2000000,checkpoint_freq=250000,selection='last model; checkpoints diagnostic only'))
(root/'reports/scale_vf').mkdir(exist_ok=True)
(root/'reports/scale_vf/multiseed_batch.json').write_text(json.dumps(jobs,indent=2))
print(json.dumps(jobs,indent=2))
