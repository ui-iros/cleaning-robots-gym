"""Matched 2x2 continuation: full-state tail curriculum x correct LR decay."""
import ast,base64,hashlib,json,re,zlib
from pathlib import Path
root=Path(__file__).resolve().parent
base=root/'kaggle/s1-50x50-visit-splitlr-s1-5m'
source=(base/'train.py').read_text()
parent=next((root/'logs/kaggle/visit_splitlr').rglob('checkpoint_4001792.zip'))
states=json.loads((root/'reports/checkpoint_routes_20261207/tail_states.json').read_text())
assert len(states)==3 and all('visited' in s for s in states)
# Replace archived replay states and restore every policy-relevant component.
source,n=re.subn(r'^        replay_states = .*$',lambda m:'        replay_states = '+repr(states),source,flags=re.M)
assert n==1
old="            self.dirt = ArrayDirt({tuple(p):d for p,d in state['dirt']})"
assert source.count(old)==1
source=source.replace(old,old+"\n            self.visited = {tuple(p) for p in state['visited']}")
a=source.index("    for key in ('mlp_extractor.policy_net.0.weight'")
b=source.index('    model.policy.load_state_dict',a)
source=source[:a]+'''    for branch in ('policy_net','value_net'):
        prefix='mlp_extractor.'+branch+'.0.'
        weights[prefix+'weight']=torch.cat([weights.pop(prefix+'old_weight'),weights.pop(prefix+'new_weight')],dim=1)
        assert weights[prefix+'weight'].shape[1]==23
'''+source[b:]
source=source.replace('parent_training_steps=25003648','parent_training_steps=29005440')
source=source.replace("actor_and_critic='all weights restored'","actor_and_critic='all weights restored from diagnostic 4M visited checkpoint; split columns concatenated exactly'")
source=source.replace("curriculum='constant reset probability; disabled in evaluation'","curriculum='matched tail-state replay including visited history; disabled in evaluation'")
compile(source,'tail_checkpoint','exec')
jobs=[]
for replay in (0.,.1):
 for rate in (3e-7,3e-6):
  label=f'p{int(100*replay)}-lr{1 if rate==3e-7 else 10}'
  slug=f's1-50-tail4m-{label}-s1-2m'
  cfg=json.loads((base/'task.json').read_text());cfg['replay_probability']=replay
  assert cfg['stay_cost']==cfg['blocked_move_penalty']==0
  args=json.loads((base/'launch_args.json').read_text())
  for flag,value in {'--run-name':slug,'--output-root':'/kaggle/working/tail_checkpoint','--timesteps':'2000000','--learning-rate':str(rate),'--final-learning-rate':str(rate/10),'--eval-freq':'250000','--checkpoint-freq':'250000'}.items():args[args.index(flag)+1]=value
  nb=json.loads((base/'run.ipynb').read_text());meta=json.loads((base/'kernel-metadata.json').read_text())
  meta.update(id='chevin77/'+slug,title=slug)
  code="import base64,zlib,subprocess,sys\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
  code+=f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({base64.b64encode(parent.read_bytes()).decode()!r}))\nPath('/kaggle/working/train.py').write_bytes(zlib.decompress(base64.b64decode({base64.b64encode(zlib.compress(source.encode(),9)).decode()!r})))\nPath('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
  nb['cells'][0]['source']=code.splitlines(True)
  dest=root/'kaggle'/slug;dest.mkdir(exist_ok=True)
  for name,obj in [('run.ipynb',nb),('task.json',cfg),('launch_args.json',args),('kernel-metadata.json',meta)]: (dest/name).write_text(json.dumps(obj,indent=2))
  (dest/'train.py').write_text(source)
  jobs.append(dict(id=meta['id'],directory=str(dest),parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),parent_type='diagnostic checkpoint 4001792',replay=replay,old_parameter_lr=[rate,rate/10],visited_lr=[1e-5,1e-6],seed=1,budget=2000000,checkpoint_interval=250000,features=23,forced_actions=False))
out=root/'reports/tail_checkpoint';out.mkdir(exist_ok=True)
(out/'batch.json').write_text(json.dumps(jobs,indent=2))
print(json.dumps(jobs,indent=2))
