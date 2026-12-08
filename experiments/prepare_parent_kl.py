"""Build a matched KL-to-parent pilot with auditable embedded sources."""
import ast, base64, hashlib, inspect, json, textwrap, zlib
from pathlib import Path
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parent
BASE = ROOT/'kaggle/s1-50-scale0p01-vf0p05-s2'
PARENT = ROOT/'logs/kaggle/scale_vf_multiseed_v2/s2/parent_model.zip'

def build():
    source = (BASE/'train.py').read_text()
    method = textwrap.dedent(inspect.getsource(PPO.train))
    needle = 'loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss'
    assert method.count(needle) == 1
    method = method.replace(needle, '''with th.no_grad():
                reference = self.parent_policy.get_distribution(rollout_data.observations).distribution
            current = self.policy.get_distribution(rollout_data.observations).distribution
            parent_kl = th.distributions.kl_divergence(reference, current).mean()
            self.parent_kl_values.append(float(parent_kl.detach()))
            loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss + PARENT_KL_COEF * parent_kl''')
    helper = '''
import copy
import torch as th
from torch.nn import functional as F
from stable_baselines3.common.utils import explained_variance

class ParentKLPPO(PPO):
'''+textwrap.indent(method, '    ')+'\n'
    source = source.replace('class VisitedLRPPO(PPO):',helper+'\nclass VisitedLRPPO(ParentKLPPO):')
    source = source.replace('        measurements=[]', '        measurements=[]\n        self.parent_kl_values=[]')
    source = source.replace('timesteps=self.num_timesteps,**', 'timesteps=self.num_timesteps,parent_kl_mean=float(np.mean(self.parent_kl_values)),parent_kl_max=float(np.max(self.parent_kl_values)),**')
    setup = '''    model.parent_policy=copy.deepcopy(model.policy)
    model.parent_policy.set_training_mode(False)
    for p in model.parent_policy.parameters():
        p.requires_grad_(False)
    assert {id(p) for g in model.policy.optimizer.param_groups for p in g['params']} == {id(p) for p in model.policy.parameters() if p.requires_grad}
    write_json(out/'parent_kl_protocol.json', dict(coefficient=PARENT_KL_COEF, direction='KL(parent || current)', reference='fixed initial parent', reward_unchanged=True))
'''
    source = source.replace('    model.diagnostic_out=out',setup+'    model.diagnostic_out=out')
    jobs=[]
    # Coefficient 1 is a pilot choice, not an established optimum. Zero is matched control.
    for coef in (0.,1.):
        slug=f's1-50-parentkl{int(coef)}-s2'
        dest=ROOT/'kaggle'/slug;dest.mkdir(exist_ok=True)
        src=f'PARENT_KL_COEF={coef}\n'+source
        # Keep future-import ordering if present.
        src=source.replace('VF_COEF=0.05',f'VF_COEF=0.05\nPARENT_KL_COEF={coef}')
        compile(src,slug,'exec')
        args=json.loads((BASE/'launch_args.json').read_text())
        args[args.index('--run-name')+1]=slug
        cfg=json.loads((BASE/'task.json').read_text())
        meta=json.loads((BASE/'kernel-metadata.json').read_text());meta.update(id='chevin77/'+slug,title=slug)
        nb=json.loads((BASE/'run.ipynb').read_text())
        payload=base64.b64encode(zlib.compress(src.encode(),9)).decode()
        code="import base64,zlib,subprocess,sys,hashlib\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
        code+=f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({base64.b64encode(PARENT.read_bytes()).decode()!r}))\n"
        code+=f"Path('/kaggle/working/train.py').write_bytes(zlib.decompress(base64.b64decode({payload!r})))\n"
        digest=hashlib.sha256(src.encode()).hexdigest()
        code+=f"assert hashlib.sha256(Path('/kaggle/working/train.py').read_bytes()).hexdigest()=={digest!r}\n"
        code+=f"Path('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
        nb['cells']=[dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(True))]
        assert zlib.decompress(base64.b64decode(payload)).decode()==src
        for name,obj in [('run.ipynb',nb),('kernel-metadata.json',meta),('launch_args.json',args),('task.json',cfg)]:
            (dest/name).write_text(json.dumps(obj,indent=2))
        (dest/'train.py').write_text(src)
        jobs.append(dict(kernel=meta['id'],source_sha256=digest,coefficient=coef))
    print(json.dumps(jobs,indent=2))

if __name__=='__main__':build()
