"""Matched 2x2 critic LR x entropy pilots, with real rollout/gradient logging."""
import base64,hashlib,json,zlib
from pathlib import Path
root=Path(__file__).resolve().parent
base=root/'kaggle/s1-50x50-charge80-slow-s1-5m'
original=(base/'train.py').read_text()
def replace(s,a,b):
    assert s.count(a)==1,(a,s.count(a))
    return s.replace(a,b)
source=replace(original,"        c = self.config\n        discharge_factor", "        c = self.config\n        dock_before = self.pos == self.dock\n        battery_before = self.battery\n        discharge_factor")
source=replace(source,"'action':self.ACTIONS[a],'is_success'", "'dock_before':dock_before,'battery_before':battery_before,'action':self.ACTIONS[a],'is_success'")
source=replace(source,"            group['lr']=new_lr if group.get('visited',False) else old_lr", "            group['lr']=(CRITIC_LR_END+(CRITIC_LR_START-CRITIC_LR_END)*self._current_progress_remaining) if group.get('critic',False) else (new_lr if group.get('visited',False) else old_lr)")
train='''    def train(self):
        original_clip=torch.nn.utils.clip_grad_norm_
        measurements=[]
        def measured_clip(parameters,max_norm,*args,**kwargs):
            norms={'actor':0.,'critic':0.}
            for name,p in self.policy.named_parameters():
                if p.grad is not None:
                    key='critic' if ('mlp_extractor.value_net.' in name or name.startswith('value_net.')) else 'actor'
                    norms[key]+=float(p.grad.detach().square().sum())
            total=original_clip(parameters,max_norm,*args,**kwargs)
            measurements.append(dict(actor_norm=norms['actor']**.5,critic_norm=norms['critic']**.5,clip_factor=min(1.,float(max_norm)/(float(total)+1e-6))))
            return total
        torch.nn.utils.clip_grad_norm_=measured_clip
        try:
            super().train()
        finally:
            torch.nn.utils.clip_grad_norm_=original_clip
        if measurements:
            with (self.diagnostic_out/'gradient.jsonl').open('a') as f:
                f.write(json.dumps(dict(timesteps=self.num_timesteps,**{k:float(np.mean([r[k] for r in measurements])) for k in measurements[0]}))+'\\n')

'''
source=replace(source,'class ArrayDirt:',train+'class ArrayDirt:')
a=source.index('    new_params=[p for n,p in model.policy.named_parameters()')
b=source.index('    cb = LearningCurveCallback',a)
source=source[:a]+'''    groups=[]
    for name,p in model.policy.named_parameters():
        critic='mlp_extractor.value_net.' in name or name.startswith('value_net.')
        visited=name.endswith('new_weight')
        groups.append(dict(params=[p],lr=CRITIC_LR_START if critic else (1e-5 if visited else args.learning_rate),critic=critic,visited=visited))
    model.policy.optimizer=torch.optim.Adam(groups,eps=1e-5)
    model.diagnostic_out=out
    write_json(out/'optimizer_groups.json',dict(actor_old=[args.learning_rate,args.final_learning_rate],actor_visited=[1e-5,1e-6],critic=[CRITIC_LR_START,CRITIC_LR_END],shared_grad_clip=.5))
'''+source[b:]
source=replace(source,"        for i, info in enumerate(self.locals['infos']):",'''        if not hasattr(self,'action_totals'):
            self.action_totals=dict(steps=0,charge=0,dock_low_steps=0,dock_low_charge=0,depletions=0)
        for info in self.locals['infos']:
            self.action_totals['steps']+=1
            self.action_totals['charge']+=int(info['action']=='Charge')
            low=info['dock_before'] and info['battery_before']<=20
            self.action_totals['dock_low_steps']+=int(low)
            self.action_totals['dock_low_charge']+=int(low and info['action']=='Charge')
            self.action_totals['depletions']+=int(info['battery_depleted'])
        for i, info in enumerate(self.locals['infos']):''')
source=replace(source,"        self._set_entropy()\n\n    def _on_step", "        self._set_entropy()\n        with (self.out/'training_actions.jsonl').open('a') as f:\n            f.write(json.dumps(dict(timesteps=self.num_timesteps,**self.action_totals))+'\\n')\n\n    def _on_step")
parent=next((root/'logs/kaggle/lowbattery_curriculum/p5').rglob('last_model.zip'))
cfg=json.loads((base/'task.json').read_text());jobs=[]
for critic,start,end in [('base',3e-7,3e-8),('fast',1e-4,1e-5)]:
    for entropy,ent_start,ent_end in [('decay','.01','.001'),('high','.05','.05')]:
        slug=f's1-50-charge-c{critic}-e{entropy}-s1-5m'
        src=source.replace('class VisitedLRPPO(PPO):',f'CRITIC_LR_START={start!r}\nCRITIC_LR_END={end!r}\n\nclass VisitedLRPPO(PPO):')
        compile(src,slug,'exec')
        args=json.loads((base/'launch_args.json').read_text())
        for flag,value in {'--run-name':slug,'--output-root':'/kaggle/working/charge_factorial','--ent-coef':ent_start,'--final-ent-coef':ent_end}.items():args[args.index(flag)+1]=value
        packed=base64.b64encode(zlib.compress(src.encode(),9)).decode();payload=base64.b64encode(parent.read_bytes()).decode()
        code="import base64,zlib,subprocess,sys\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
        code+=f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({payload!r}))\nPath('/kaggle/working/train.py').write_bytes(zlib.decompress(base64.b64decode({packed!r})))\nPath('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
        nb=json.loads((base/'run.ipynb').read_text());nb['cells'][0]['source']=code.splitlines(True)
        meta=json.loads((base/'kernel-metadata.json').read_text());meta.update(id='moochy/'+slug,title=slug)
        dest=root/'kaggle'/slug;dest.mkdir(exist_ok=True)
        for name,obj in [('run.ipynb',nb),('task.json',cfg),('launch_args.json',args),('kernel-metadata.json',meta)]: (dest/name).write_text(json.dumps(obj,indent=2))
        (dest/'train.py').write_text(src)
        jobs.append(dict(id=meta['id'],critic_lr=[start,end],entropy=[ent_start,ent_end],parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest()))
out=root/'reports/charge_factorial';out.mkdir(exist_ok=True)
(out/'batch.json').write_text(json.dumps(jobs,indent=2))
print(json.dumps(jobs))
