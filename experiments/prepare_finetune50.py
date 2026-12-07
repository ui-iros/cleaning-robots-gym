"""Warm-start actor and critic from the best archived last model; fresh optimizer."""
import base64,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
parent=next((ROOT/'logs/kaggle/scale50_tuning/s1-50x50-np-entropy001-s0').rglob('last_model.zip'))
payload=base64.b64encode(parent.read_bytes()).decode()
digest=hashlib.sha256(parent.read_bytes()).hexdigest()
source=(ROOT/'kaggle/s1-50x50-resume-p25-h10000-s0-10m/train.py').read_text()
source=source.replace("probability = c.replay_probability * max(0., 1.-progress/.8)","probability = c.replay_probability")
needle='    cb = LearningCurveCallback(config, out, args.eval_freq, args.mean_window,'
warm='''    import io, zipfile, hashlib
    parent_path = Path('/kaggle/working/parent_model.zip')
    if not parent_path.exists():
        parent_path = Path(__file__).with_name('parent_model.zip')
    with zipfile.ZipFile(parent_path) as archive:
        weights = torch.load(io.BytesIO(archive.read('policy.pth')), map_location='cpu', weights_only=True)
    model.policy.load_state_dict(weights, strict=True)
    assert all(torch.equal(v.cpu(), weights[k].cpu()) for k,v in model.policy.state_dict().items())
    write_json(out/'warm_start.json', dict(parent_sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest(),
        parent_training_steps=10000000, optimizer='fresh Adam', actor_and_critic='all weights restored',
        curriculum='constant reset probability; disabled in evaluation'))
'''
assert needle in source;source=source.replace(needle,warm+needle)
compile(source,'finetune','exec')
base=json.loads((ROOT/'kaggle/s1-50x50-np-entropy001-s0/task.json').read_text())
jobs=[]
for prob in (0.,.1):
 for lr in ('0.00001','0.00003'):
  slug=f's1-50x50-ft-p{int(prob*100)}-lr{1 if lr=="0.00001" else 3}-s0-5m'
  owner='chevin77' if prob==0 else 'moochy'
  cfg={**base,'max_steps':10000,'replay_probability':prob}
  args=['--config','/kaggle/working/task.json','--seed','0','--timesteps','5000000','--reward-scale','.01',
   '--gamma','.995','--gae-lambda','.995','--rollout-steps','256','--ent-coef','.005','--final-ent-coef','.001',
   '--learning-rate',lr,'--final-learning-rate','.000001','--clip-range','.05','--eval-freq','500000',
   '--checkpoint-freq','1000000','--n-envs','8','--threads','1','--run-name',slug,'--output-root','/kaggle/working/finetune50']
  folder=ROOT/'kaggle'/slug;folder.mkdir(exist_ok=False)
  code="import base64,subprocess,sys\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
  code+=f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({payload!r}))\nPath('/kaggle/working/train.py').write_text({source!r})\nPath('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
  nb=dict(cells=[dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(True))],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5)
  meta=dict(id=f'{owner}/{slug}',title=slug,code_file='run.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=True,dataset_sources=[],competition_sources=[],kernel_sources=[])
  for name,obj in [('run.ipynb',nb),('task.json',cfg),('kernel-metadata.json',meta),('launch_args.json',args)]:
   (folder/name).write_text(json.dumps(obj,indent=2))
  (folder/'train.py').write_text(source);(folder/'parent_model.zip').write_bytes(parent.read_bytes())
  jobs.append(dict(id=meta['id'],parent_sha256=digest,curriculum_probability=prob,learning_rate=float(lr),additional_timesteps=5000000))
out=ROOT/'reports/finetune50';out.mkdir(exist_ok=True);(out/'batch.json').write_text(json.dumps(jobs,indent=2))
print(json.dumps(jobs,indent=2))
