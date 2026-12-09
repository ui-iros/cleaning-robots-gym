"""Colab speed pilots on pending Stage 2 14x14 seeds 3 and 4."""
import base64
import hashlib
import json
import zlib
from pathlib import Path

ROOT=Path(__file__).resolve().parent
base=ROOT/'kaggle/s2-14x14-final7-ent003-s0-40m'
original=(base/'train.py').read_text(encoding='utf-8')
cfg=json.loads((base/'task.json').read_text(encoding='utf-8'))
base_args=json.loads((base/'launch_args.json').read_text(encoding='utf-8'))
old='''        exogenous = 0.
        for p in self.cleanable_cells:
            d = self.dirt[p]
            if self.np_random.random() >= c.dirt_spawn_probability:
                continue
            increment = c.dirt_weights[self._category(d)] * float(self.np_random.uniform(*c.dirt_increment))
            self.dirt[p] = min(c.dmax, d + increment)
            exogenous += self.dirt[p] - d
        after = sum(self.dirt.values())'''
new='''        exogenous = 0.
        spawn_draws = self.np_random.random(len(self.cleanable_cells))
        for index in np.flatnonzero(spawn_draws < c.dirt_spawn_probability):
            p = self.cleanable_cells[int(index)]
            d = self.dirt[p]
            increment = c.dirt_weights[self._category(d)] * float(self.np_random.uniform(*c.dirt_increment))
            self.dirt[p] = min(c.dmax, d + increment)
            exogenous += self.dirt[p] - d
        after = sum(self.dirt.values())'''
if old not in original:
    raise RuntimeError('Stage 2 source changed')
optimized=original.replace(old,new)
compile(optimized,'stage2_14_vectorized_spawn.py','exec')
records=[]
for seed in (3,4):
    for variant in ('eval1m','spawn_vector'):
        source=original if variant=='eval1m' else optimized
        slug=f's2-14x14-s{seed}-{variant}-20m'
        folder=ROOT/'colab'/slug
        folder.mkdir(parents=True,exist_ok=True)
        args=list(base_args)
        for key,value in (('--seed',str(seed)),('--timesteps','20000000'),
                          ('--run-name',slug),('--output-root','/content/stage2_14_speed'),
                          ('--eval-freq','1000000' if variant=='eval1m' else '200000')):
            args[args.index(key)+1]=value
        payload=base64.b64encode(zlib.compress(source.encode(),9)).decode()
        code='import base64,zlib,subprocess,sys,time,shutil\nfrom pathlib import Path\n'
        code += "subprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
        code += "Path('/content/task.json').write_text("+repr(json.dumps(cfg))+")\n"
        code += "Path('/content/train.py').write_bytes(zlib.decompress(base64.b64decode("+repr(payload)+")))\n"
        code += "assert __import__('hashlib').sha256(Path('/content/train.py').read_bytes()).hexdigest()=="+repr(hashlib.sha256(source.encode()).hexdigest())+"\n"
        args[args.index('--config')+1]='/content/task.json'
        code += "subprocess.run([sys.executable,'-u','/content/train.py']+"+repr(args)+",check=True)\n"
        code += "archive=shutil.make_archive('/content/"+slug+"','zip','/content/stage2_14_speed/14x14/"+slug+"')\n"
        code += "from google.colab import files\nfiles.download(archive)\n"
        nb={'cells':[{'cell_type':'markdown','metadata':{},'source':[f'# {slug}\n',
                         'Stage 2 14x14 speed pilot. 20M transitions, seed '+str(seed)+'.\n']},
                     {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],
                      'source':code.splitlines(True)}],
            'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},
            'nbformat':4,'nbformat_minor':5}
        (folder/'run.ipynb').write_text(json.dumps(nb),encoding='utf-8')
        (folder/'task.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
        (folder/'train.py').write_text(source,encoding='utf-8')
        (folder/'launch_args.json').write_text(json.dumps(args,indent=2),encoding='utf-8')
        records.append({'seed':seed,'variant':variant,'slug':slug,
                        'source_sha256':hashlib.sha256(source.encode()).hexdigest(),
                        'eval_freq':int(args[args.index('--eval-freq')+1]),
                        'timesteps':20000000,
                        'rng_note':'vectorized spawn draws change seeded trajectories but preserve per-cell spawn law' if variant=='spawn_vector' else 'original environment'})
report=ROOT/'reports/stage2_14_colab_speed'
report.mkdir(parents=True,exist_ok=True)
(report/'batch.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
print(json.dumps(records,indent=2))
