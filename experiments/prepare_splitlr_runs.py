"""Matched split-LR pilot and on-policy states near remaining dirt."""
import base64,hashlib,json,copy
from pathlib import Path
import torch
from scale50_diagnostics import load_env
from trace_last_policy import load_actor
root=Path(__file__).resolve().parent
base=root/'kaggle/s1-50x50-p5next-control-s0-5m'
source=(base/'train.py').read_text();cfg=json.loads((base/'task.json').read_text())
parent=next((root/'logs/kaggle/lowbattery_curriculum/p5').rglob('last_model.zip'))
ns=load_env(source);e=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**{**cfg,'replay_probability':0.,'max_steps':30000}))
e.reset(seed=2026);predict=load_actor(parent);torch.set_num_threads(1)
remaining=json.loads((root/'reports/lowbattery_curriculum/p5_30k_trajectory.json').read_text())['checkpoints'][-1]['remaining']
targets={tuple(r['pos']) for r in remaining};states=[];covered=set()
for t in range(16000):
    near={p for p in targets if abs(p[0]-e.pos[0])+abs(p[1]-e.pos[1])<=3 and e.dirt[p]>0}
    if near-covered:
        states.append(dict(step=t,pos=list(e.pos),battery=e.battery,dirt=[[list(p),float(d)] for p,d in e.dirt.items()]))
        covered.update(near)
    e.step(predict(e._obs())[0])
assert states
split='''
class SplitLRPPO(PPO):
    def _update_learning_rate(self, optimizers):
        actor_lr = self.lr_schedule(self._current_progress_remaining)
        critic_lr = 1e-6 + (3e-5-1e-6)*self._current_progress_remaining
        self.logger.record('train/learning_rate', actor_lr)
        self.logger.record('train/critic_learning_rate', critic_lr)
        for group in self.policy.optimizer.param_groups:
            group['lr'] = critic_lr if group['role']=='critic' else actor_lr

'''
groups='''    actor_params = [p for n,p in model.policy.named_parameters() if 'policy_net' in n or 'action_net' in n]
    critic_params = [p for n,p in model.policy.named_parameters() if 'value_net' in n]
    assert set(map(id,actor_params)).isdisjoint(set(map(id,critic_params)))
    assert set(map(id,actor_params+critic_params)) == set(map(id,model.policy.parameters()))
    model.policy.optimizer = torch.optim.Adam([
        dict(params=actor_params,lr=args.learning_rate,role='actor'),
        dict(params=critic_params,lr=3e-5,role='critic')],eps=1e-5)
'''
jobs=[]
for label in ('control','split','splitroute'):
    src=source;args=json.loads((base/'launch_args.json').read_text())
    if label!='control':
        src=src.replace('class ArrayDirt:',split+'class ArrayDirt:').replace("model = PPO('MlpPolicy'","model = SplitLRPPO('MlpPolicy'")
        src=src.replace("    write_json(out/'warm_start.json'",groups+"    write_json(out/'warm_start.json'")
        args[args.index('--learning-rate')+1]='0.000001'
        args[args.index('--final-learning-rate')+1]='0.0000001'
    if label=='splitroute':
        src='\n'.join('        replay_states = '+repr(states) if l.startswith('        replay_states = ') else l for l in src.splitlines())+'\n'
    compile(src,'train','exec')
    slug=f's1-50x50-splitlr-{label}-s0-5m'
    dest=root/'kaggle'/slug;dest.mkdir(exist_ok=False)
    args[args.index('--run-name')+1]=slug;args[args.index('--output-root')+1]='/kaggle/working/splitlr'
    payload=base64.b64encode(parent.read_bytes()).decode()
    code="import base64,subprocess,sys\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    code+=f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({payload!r}))\nPath('/kaggle/working/train.py').write_text({src!r})\nPath('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
    nb=json.loads((base/'run.ipynb').read_text());nb['cells'][0]['source']=code.splitlines(True)
    meta=json.loads((base/'kernel-metadata.json').read_text());meta.update(id='moochy/'+slug,title=slug)
    for name,obj in [('run.ipynb',nb),('task.json',cfg),('launch_args.json',args),('kernel-metadata.json',meta)]:
        (dest/name).write_text(json.dumps(obj,indent=2))
    (dest/'train.py').write_text(src)
    jobs.append(dict(id=meta['id'],parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),label=label))
out=root/'reports/splitlr';out.mkdir(exist_ok=True)
(out/'batch.json').write_text(json.dumps(jobs,indent=2));(out/'states.json').write_text(json.dumps(states))
print(json.dumps(dict(jobs=jobs,curriculum_states=len(states),covered_targets=len(covered))))
