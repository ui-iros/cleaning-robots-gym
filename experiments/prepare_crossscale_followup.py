"""Matched one-seed static pilots for entropy, residual reward, and battery exposure."""
import json
from pathlib import Path
from add_interval_checkpoints import add_checkpoints

ROOT=Path(__file__).resolve().parent
base50=ROOT/'kaggle/s1-50x50-np-entropy001-s0'
source=(base50/'train.py').read_text()
diagnostic='''
def trace_final_model(model, config):
    env=StandaloneCleaningRobotEnv(config)
    obs,_=env.reset(seed=2026)
    visited=set();seen=set();first_clean=None;last_clean=0
    counts={name:0 for name in env.ACTIONS}
    low_steps=stay_dirty=blocked=away_charge=0
    charge_before_depletion=charge_after_depletion=0
    depletion_events=[]
    for step in range(1,config.max_steps+1):
        visited.add(env.pos)
        for dr,dc in env.LOCAL_OFFSETS:
            p=env.pos[0]+dr,env.pos[1]+dc
            if env.dirt.get(p,0)>0:seen.add(p)
        action,_=model.predict(obs,deterministic=True)
        action=int(action);counts[env.ACTIONS[action]]+=1
        low_steps+=int(env.battery<=.2*config.capacity)
        stay_dirty+=int(action==6 and sum(env.dirt.values())>0)
        if action==5:
            away_charge+=int(env.pos!=env.dock)
            if env.pos==env.dock:
                charge_before_depletion+=int(env.depletions==0)
                charge_after_depletion+=int(env.depletions>0)
        obs,_,_,_,info=env.step(action)
        blocked+=int(info['blocked'])
        if info['dirt_removed']>0:last_clean=step
        if info['is_success'] and first_clean is None:first_clean=step
        if info['battery_depleted'] and len(depletion_events)<10:depletion_events.append(step)
    remaining={p for p,d in env.dirt.items() if d>0}
    result=dict(initial_battery=config.initial_battery[0],horizon=config.max_steps,
                initial_dirt=env.initial_dirt,final_dirt=float(sum(env.dirt.values())),
                first_full_clean_step=first_clean,last_clean_step=last_clean,depletions=env.depletions,
                first_depletion_steps=depletion_events,low_battery_steps=low_steps,stay_with_dirt=stay_dirty,
                blocked=blocked,away_charge=away_charge,actions=counts,
                dock_charge_actions_before_first_depletion=charge_before_depletion,
                dock_charge_actions_after_first_depletion=charge_after_depletion,
                remaining_cells=len(remaining),remaining_never_visited=len(remaining-visited),
                remaining_never_seen=len(remaining-seen),visited_cleanable_cells=len(visited&set(env.cleanable_cells)))
    env.close()
    return result

'''
source=source.replace('def write_json(path,value):',diagnostic+'def write_json(path,value):',1)
needle="    finally:\n        if hasattr(cb, 'file')"
assert source.count(needle)==1
source=source.replace(needle,"""        # Native training condition and a common full-battery test are kept separate.
        standard_horizon=10000 if config.grid_size==50 else 500
        conditions={'native':config, 'standard_b100':TaskConfig(**{**asdict(config),
                    'initial_battery':(100.,100.), 'max_steps':standard_horizon})}
        for label,eval_config in conditions.items():
            write_json(out/f'final_trace_{label}.json',trace_final_model(model,eval_config))
    finally:
        if hasattr(cb, 'file')""",1)
source=add_checkpoints(source)
compile(source,'crossscale','exec')
records=[]
for grid,variant in [(50,'h8000'),(50,'b20'),(50,'sqrt'),(7,'entropy001'),(7,'b20'),(7,'sqrt')]:
    base=(json.loads((base50/'task.json').read_text()) if grid==50 else
          json.loads((ROOT/'logs/final_runs/latest/static_7x7/seed_0/manifest.json').read_text())['config'])
    cfg=dict(base,low_battery_multiplier=1.,low_battery_threshold=.2)
    cfg['max_steps']=8000 if variant=='h8000' else 6000 if grid==50 else 500
    if variant=='b20':cfg['initial_battery']=[20.,20.]
    if variant=='sqrt':cfg['remaining_exponent']=.5
    slug=f's1-{grid}x{grid}-e001-{variant}-s0-10m'
    owner='chevin77' if grid==50 else 'moochy'
    args=['--grid',str(grid),'--seed','0','--horizon',str(cfg['max_steps']),'--timesteps','10000000',
          '--config','/kaggle/working/task.json','--reward-scale','0.01','--gae-lambda','0.995',
          '--gamma','0.995','--rollout-steps','256','--ent-coef','0.03','--final-ent-coef','0.01',
          '--learning-rate','0.0001','--final-learning-rate','0.000001',
          '--eval-freq','1000000' if grid==50 else '50000','--n-envs','8','--threads','1',
          '--run-name',slug,'--output-root','/kaggle/working/crossscale_followup']
    folder=ROOT/'kaggle'/slug;folder.mkdir(exist_ok=True)
    code="import subprocess,sys\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    code+=f"Path('/kaggle/working/train.py').write_text({source!r})\nPath('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
    nb=dict(cells=[dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(True))],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5)
    meta=dict(id=f'{owner}/{slug}',title=slug,code_file='run.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=True,dataset_sources=[],competition_sources=[],kernel_sources=[])
    for name,obj in [('run.ipynb',nb),('task.json',cfg),('kernel-metadata.json',meta),('launch_args.json',args)]:
        (folder/name).write_text(json.dumps(obj,indent=2))
    (folder/'train.py').write_text(source)
    records.append(dict(id=meta['id'],grid=grid,variant=variant,seed=0,budget=10000000,horizon=cfg['max_steps'],
                        final_entropy=.01,initial_battery=cfg['initial_battery'],remaining_exponent=cfg['remaining_exponent']))
out=ROOT/'reports/crossscale_followup';out.mkdir(exist_ok=True)
(out/'batch.json').write_text(json.dumps(records,indent=2))
print(json.dumps(records,indent=2))
