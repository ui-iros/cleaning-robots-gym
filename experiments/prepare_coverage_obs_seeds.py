"""Five coverage-observation ablations, seeds 6-10, from the same P5 parent."""
import base64, hashlib, json, zlib
from pathlib import Path
root=Path(__file__).resolve().parent
base=root/'kaggle/s1-50x50-bneck-entropy01-s0-5m'
parent=next((root/'logs/kaggle/lowbattery_curriculum/p5').rglob('last_model.zip'))
src=(base/'train.py').read_text()
src=src.replace("{'local':14, 'global_current':7, 'local_global':15,\n                                'local_global_stagnation':16}","{'local':14, 'local_coverage':15, 'global_current':7, 'local_global':15,\n                                'local_global_stagnation':16}")
src=src.replace("('local','global_current','local_global','local_global_stagnation')","('local','local_coverage','global_current','local_global','local_global_stagnation')")
src=src.replace("        return np.array([row,col,battery,*local,*(self._relative_dock()/3)],dtype=np.float32)","        if c.observation_mode == 'local_coverage':\n            coverage = len(getattr(self, 'visited_cleanable', set()))/len(self.cleanable_cells)\n            return np.array([row,col,battery,*local,2*coverage-1,*(self._relative_dock()/3)],dtype=np.float32)\n        return np.array([row,col,battery,*local,*(self._relative_dock()/3)],dtype=np.float32)")
src=src.replace("        self.pos = self.dock\n        self.battery =", "        self.pos = self.dock\n        self.visited_cleanable = set()\n        self.battery =")
src=src.replace("        self.steps += 1\n        return self._obs()", "        if self.pos in self.cleanable_cells:\n            self.visited_cleanable.add(self.pos)\n        self.steps += 1\n        return self._obs()")
adapter="""    state=model.policy.state_dict()
    for key in ('mlp_extractor.policy_net.0.weight','mlp_extractor.value_net.0.weight'):
        if weights[key].shape != state[key].shape:
            expanded=state[key].clone()
            expanded[:, :weights[key].shape[1]] = weights[key]
            weights[key]=expanded
"""
src=src.replace('    model.policy.load_state_dict(weights, strict=True)',adapter+'    model.policy.load_state_dict(weights, strict=True)')
compile(src,'train','exec')
cfg=json.loads((base/'task.json').read_text());cfg['observation_mode']='local_coverage'
args0=json.loads((base/'launch_args.json').read_text());jobs=[]
for seed in range(6,11):
    slug=f's1-50x50-coverageobsfix-seed{seed}-5m'; dest=root/'kaggle'/slug;dest.mkdir(exist_ok=False)
    args=list(args0);args[args.index('--seed')+1]=str(seed);args[args.index('--run-name')+1]=slug;args[args.index('--output-root')+1]='/kaggle/working/coverageobs'
    packed=base64.b64encode(zlib.compress(src.encode(),9)).decode();payload=base64.b64encode(parent.read_bytes()).decode()
    code="import base64,zlib,subprocess,sys\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    code+=f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({payload!r}))\nPath('/kaggle/working/train.py').write_bytes(zlib.decompress(base64.b64decode({packed!r})))\nPath('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
    nb=json.loads((base/'run.ipynb').read_text());nb['cells'][0]['source']=code.splitlines(True)
    meta=json.loads((base/'kernel-metadata.json').read_text());meta.update(id='chevin77/'+slug,title=slug)
    for name,obj in [('run.ipynb',nb),('task.json',cfg),('launch_args.json',args),('kernel-metadata.json',meta)]: (dest/name).write_text(json.dumps(obj,indent=2))
    (dest/'train.py').write_text(src);jobs.append(dict(id=meta['id'],seed=seed,observation_mode='local_coverage',parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest()))
out=root/'reports/coverageobs';out.mkdir(exist_ok=True);(out/'batch.json').write_text(json.dumps(jobs,indent=2));print(json.dumps(jobs))
