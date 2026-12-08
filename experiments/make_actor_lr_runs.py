import base64, hashlib, json, zlib
from pathlib import Path

R = Path(__file__).resolve().parent
B = R / 'kaggle/s1-50x50-ent001-seed5-5m'
P = R / 'logs/kaggle/ent001_multiseed/seed5/ent001_multiseed/50x50/s1-50x50-ent001-seed5-5m/last_model.zip'
s = (B/'train.py').read_text().replace('parent_training_steps=25003648','parent_training_steps=5001216')
s = s.replace('class ArrayDirt:', '''class ActorLRPPO(PPO):
    def _update_learning_rate(self, optimizers):
        f=min(1.,max(0.,(1.-self._current_progress_remaining)/self.lr_decay_fraction))
        a=self.actor_lr_start+f*(self.actor_lr_end-self.actor_lr_start)
        c=self.critic_lr_start+f*(self.critic_lr_end-self.critic_lr_start)
        for g in self.policy.optimizer.param_groups: g['lr']=a if g.get('role')=='actor' else c

class ArrayDirt:''')
s = s.replace("model = PPO('MlpPolicy'", "model = ActorLRPPO('MlpPolicy'")
mark = '    cb = LearningCurveCallback(config, out, args.eval_freq'
setup = '''    actor=[p for n,p in model.policy.named_parameters() if n.startswith('mlp_extractor.policy_net.') or n.startswith('action_net.')]
    ids={id(p) for p in actor}; critic=[p for n,p in model.policy.named_parameters() if id(p) not in ids]
    model.policy.optimizer=torch.optim.Adam([dict(params=actor,role='actor'),dict(params=critic,role='critic')],eps=1e-5)
    model.actor_lr_start=args.actor_learning_rate; model.actor_lr_end=args.actor_final_learning_rate
    model.critic_lr_start=args.learning_rate; model.critic_lr_end=args.final_learning_rate; model.lr_decay_fraction=args.lr_decay_fraction
    assert {id(p) for g in model.policy.optimizer.param_groups for p in g['params']} == {id(p) for p in model.policy.parameters()}
    write_json(out/'actor_critic_lr.json',dict(actor_lr=[args.actor_learning_rate,args.actor_final_learning_rate],critic_lr=[args.learning_rate,args.final_learning_rate],actor_parameters=len(actor),critic_parameters=len(critic)))
'''
assert mark in s
s=s.replace(mark,setup+mark)
s=s.replace("    p.add_argument('--learning-rate'", "    p.add_argument('--actor-learning-rate',type=float,default=3e-6)\n    p.add_argument('--actor-final-learning-rate',type=float,default=3e-7)\n    p.add_argument('--learning-rate'",1)
compile(s,'actor_lr','exec')
cfg=json.loads((B/'task.json').read_text()); cfg['replay_probability']=0
for tag,a,b in (('control',3e-6,3e-7),('slow',3e-7,3e-8)):
    slug=f's1-50-ent001-actorlr-{tag}-s2'; d=R/'kaggle'/slug; d.mkdir(exist_ok=True)
    args=json.loads((B/'launch_args.json').read_text())
    vals={'--seed':'2','--timesteps':'2000000','--run-name':slug,'--output-root':'/kaggle/working/actorlr','--learning-rate':'3e-6','--final-learning-rate':'3e-7','--actor-learning-rate':str(a),'--actor-final-learning-rate':str(b)}
    for k,v in vals.items():
        if k in args: args[args.index(k)+1]=v
        else: args += [k,v]
    packed=base64.b64encode(zlib.compress(s.encode(),9)).decode(); parent=base64.b64encode(P.read_bytes()).decode(); digest=hashlib.sha256(s.encode()).hexdigest()
    code="import base64,zlib,subprocess,sys,hashlib\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    code+=f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({parent!r}))\nPath('/kaggle/working/train.py').write_bytes(zlib.decompress(base64.b64decode({packed!r})))\nassert hashlib.sha256(Path('/kaggle/working/train.py').read_bytes()).hexdigest()=={digest!r}\nPath('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
    nb={'cells':[{'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':code.splitlines(True)}],'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'nbformat':4,'nbformat_minor':5}
    meta=json.loads((B/'kernel-metadata.json').read_text()); meta.update(id='chevin77/'+slug,title=slug)
    for n,o in [('run.ipynb',nb),('kernel-metadata.json',meta),('launch_args.json',args),('task.json',cfg)]: (d/n).write_text(json.dumps(o,indent=2))
    (d/'train.py').write_text(s)
print('created and compiled actor-LR runs')
