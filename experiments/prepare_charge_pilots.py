"""Matched charging pilots with 80% low-battery starts and explicit dock tests."""
import base64,hashlib,json,zlib
from pathlib import Path
from scale50_diagnostics import load_env
root=Path(__file__).resolve().parent;base=root/'kaggle/s1-50x50-visit-lowbattery-s1-5m'
source=(base/'train.py').read_text().replace('self.np_random.random() < .2:', 'self.np_random.random() < .8:')
probe='''        dock_tests=[]
        for battery in (0.,5.,20.):
            probe_config=TaskConfig(**{**asdict(self.config),'initial_battery':(battery,battery),'charging_curriculum':False,'max_steps':2000})
            probe_env=StandaloneCleaningRobotEnv(probe_config)
            probe_obs,_=probe_env.reset(seed=2026)
            with torch.no_grad():
                tensor=torch.as_tensor(probe_obs,dtype=torch.float32,device=self.model.device).unsqueeze(0)
                probabilities=self.model.policy.get_distribution(tensor).distribution.probs[0].cpu().tolist()
            trace=trace_final_model(self.model,probe_config)
            dock_tests.append(dict(battery=battery,initial_probabilities=probabilities,trace=trace))
        with (self.out/'dock_tests.jsonl').open('a') as probe_file:
            probe_file.write(json.dumps(dict(timesteps=self.num_timesteps,tests=dock_tests))+'\\n')
'''
needle="        save_rows(self.out/'policy_eval.csv', self.history)"
assert source.count(needle)==1;source=source.replace(needle,needle+'\n'+probe)
compile(source,'train','exec')
cfg=json.loads((base/'task.json').read_text());ns=load_env(source)
e=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**cfg));counts={'zero':0,'low':0,'full':0}
for seed in range(100):
    e.reset(seed=seed);counts['zero' if e.battery==0 else 'full' if e.battery==100 else 'low']+=1
assert counts['low']+counts['zero']>60
parent=next((root/'logs/kaggle/lowbattery_curriculum/p5').rglob('last_model.zip'));jobs=[]
for label,start,end in [('slow','3e-7','3e-8'),('faster','1e-5','1e-6')]:
    args=json.loads((base/'launch_args.json').read_text());slug=f's1-50x50-charge80-{label}-s1-5m'
    for flag,value in {'--learning-rate':start,'--final-learning-rate':end,'--run-name':slug,'--output-root':'/kaggle/working/charge80'}.items():args[args.index(flag)+1]=value
    packed=base64.b64encode(zlib.compress(source.encode(),9)).decode();payload=base64.b64encode(parent.read_bytes()).decode()
    code="import base64,zlib,subprocess,sys\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    code+=f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({payload!r}))\nPath('/kaggle/working/train.py').write_bytes(zlib.decompress(base64.b64decode({packed!r})))\nPath('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
    nb=json.loads((base/'run.ipynb').read_text());nb['cells'][0]['source']=code.splitlines(True)
    meta=json.loads((base/'kernel-metadata.json').read_text());meta.update(id='moochy/'+slug,title=slug)
    dest=root/'kaggle'/slug;dest.mkdir(exist_ok=False)
    for name,obj in [('run.ipynb',nb),('task.json',cfg),('launch_args.json',args),('kernel-metadata.json',meta)]: (dest/name).write_text(json.dumps(obj,indent=2))
    (dest/'train.py').write_text(source);jobs.append(dict(id=meta['id'],old_lr=[start,end],new_lr=[1e-5,1e-6],parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest()))
out=root/'reports/charge80';out.mkdir(exist_ok=True);(out/'batch.json').write_text(json.dumps(dict(jobs=jobs,reset_test=counts,reset_distribution={'zero':.2,'uniform_1_20':.6,'full':.2},seed=1),indent=2))
print(json.dumps(jobs))
