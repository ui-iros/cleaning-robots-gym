"""Separate Adam parameter groups for old and appended observation columns."""
import base64,hashlib,json,zlib
from pathlib import Path
import torch
root=Path(__file__).resolve().parent
base=root/'kaggle/s1-50x50-verified-visited-s1-5m'
src=(base/'train.py').read_text()
classes='''
class SplitInput(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.old_weight = torch.nn.Parameter(layer.weight[:,:14].detach().clone())
        self.new_weight = torch.nn.Parameter(layer.weight[:,14:].detach().clone())
        self.bias = torch.nn.Parameter(layer.bias.detach().clone())
    def forward(self, x):
        return torch.nn.functional.linear(x[:,:14],self.old_weight,self.bias)+torch.nn.functional.linear(x[:,14:],self.new_weight)

class VisitedLRPPO(PPO):
    def _update_learning_rate(self, optimizers):
        old_lr=self.lr_schedule(self._current_progress_remaining)
        new_lr=1e-6+(1e-5-1e-6)*self._current_progress_remaining
        self.logger.record('train/learning_rate',old_lr)
        self.logger.record('train/visited_learning_rate',new_lr)
        for group in self.policy.optimizer.param_groups:
            group['lr']=new_lr if group.get('visited',False) else old_lr

'''
src=src.replace('class ArrayDirt:',classes+'class ArrayDirt:')
src=src.replace("model = PPO('MlpPolicy'","model = VisitedLRPPO('MlpPolicy'")
needle="    cb = LearningCurveCallback(config, out, args.eval_freq, args.mean_window,"
setup='''    for network in (model.policy.mlp_extractor.policy_net, model.policy.mlp_extractor.value_net):
        network[0]=SplitInput(network[0]).to(model.device)
    new_params=[p for n,p in model.policy.named_parameters() if n.endswith('new_weight')]
    old_params=[p for n,p in model.policy.named_parameters() if not n.endswith('new_weight')]
    assert len(new_params)==2
    model.policy.optimizer=torch.optim.Adam([dict(params=old_params,lr=args.learning_rate,visited=False),dict(params=new_params,lr=1e-5,visited=True)],eps=1e-5)
    write_json(out/'visited_optimizer.json',dict(old_lr=[args.learning_rate,args.final_learning_rate],new_lr=[1e-5,1e-6],new_columns=list(range(14,23)),format='SplitInput custom layers; load with source snapshot'))
'''
assert needle in src;src=src.replace(needle,setup+needle);compile(src,'train','exec')
# Verify forward parity and genuinely separate trainable parameters.
ns={'torch':torch,'PPO':object};exec(classes,ns)
layer=torch.nn.Linear(23,128);split=ns['SplitInput'](layer);x=torch.randn(32,23)
torch.testing.assert_close(split(x),layer(x),atol=1e-6,rtol=1e-5)
assert set(map(id,[split.new_weight])).isdisjoint({id(split.old_weight),id(split.bias)})
cfg=json.loads((base/'task.json').read_text());args=json.loads((base/'launch_args.json').read_text())
slug='s1-50x50-visit-splitlr-s1-5m';args[args.index('--run-name')+1]=slug;args[args.index('--output-root')+1]='/kaggle/working/visit_splitlr'
parent=next((root/'logs/kaggle/lowbattery_curriculum/p5').rglob('last_model.zip'))
packed=base64.b64encode(zlib.compress(src.encode(),9)).decode();payload=base64.b64encode(parent.read_bytes()).decode()
code="import base64,zlib,subprocess,sys\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
code+=f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({payload!r}))\nPath('/kaggle/working/train.py').write_bytes(zlib.decompress(base64.b64decode({packed!r})))\nPath('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
nb=json.loads((base/'run.ipynb').read_text());nb['cells'][0]['source']=code.splitlines(True)
meta=json.loads((base/'kernel-metadata.json').read_text());meta.update(id='moochy/'+slug,title=slug)
dest=root/'kaggle'/slug;dest.mkdir(exist_ok=False)
for name,obj in [('run.ipynb',nb),('task.json',cfg),('launch_args.json',args),('kernel-metadata.json',meta)]: (dest/name).write_text(json.dumps(obj,indent=2))
(dest/'train.py').write_text(src)
out=root/'reports/visit_splitlr';out.mkdir(exist_ok=True)
(out/'batch.json').write_text(json.dumps(dict(id=meta['id'],control='moochy/s1-50x50-verified-visited-s1-5m',parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),old_lr=[3e-7,3e-8],new_lr=[1e-5,1e-6],validation='syntax, layer forward parity, separate parameters'),indent=2))
print(meta['id'])
