import base64, json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'logs/final_runs/latest/static_7x7/seed_0'
SRC=(BASE/'source_snapshot.py').read_text(encoding='utf-8')
cfg=json.loads((BASE/'manifest.json').read_text(encoding='utf-8'))
args=cfg['arguments']
jobs=[('alpha40',dict(alpha=40,ent=.003)),('entend005',dict(alpha=20,ent=.005))]
records=[]
for label,v in jobs:
 slug=f's1-7x7-latest-{label}-seed0'
 run=f's1-7x7-latest-{label}-seed0'
 aa=['--grid','7','--horizon','500','--timesteps','10000000','--seed','0','--map-seed','2026','--n-envs','8','--threads','1','--gae-lambda','.995','--reward-scale','.01','--eval-freq','50000','--mean-window','100','--learning-rate','.0001','--final-learning-rate','.000001','--lr-decay-fraction','1','--ent-coef','.03','--final-ent-coef',str(v['ent']),'--entropy-decay-fraction','1','--stay-cost','0','--move-cost','.005','--blocked-move-penalty','0','--away-charge-penalty','5','--reward-mode','remaining','--alpha-global',str(v['alpha']),'--remaining-exponent','1','--global-completion-bonus','0','--observation-mode','local','--stagnation-beta','0','--stagnation-cap','50','--run-name',run,'--output-root','/kaggle/working/stage1_alpha_entropy_ablation']
 cell="from pathlib import Path\nsource=Path('/kaggle/working/train.py')\nsource.write_text("+repr(SRC)+",encoding='utf-8')\nimport subprocess,sys\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\nsubprocess.run([sys.executable,'-u',str(source)]+"+repr(aa)+",check=True)\n"
 nb={'cells':[{'cell_type':'markdown','metadata':{},'source':[f'# Stage 1 7x7 {label}, seed 0\n','Single-parameter ablation from final_runs/latest/static_7x7/seed_0.']},{'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':cell.splitlines(True)}],'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'nbformat':4,'nbformat_minor':5}
 owner='chevin77' if label=='alpha40' else 'moochy'
 dest=ROOT/'kaggle'/slug;dest.mkdir(exist_ok=True)
 meta={'id':f'{owner}/{slug}','title':slug,'code_file':'run.ipynb','language':'python','kernel_type':'notebook','is_private':True,'enable_gpu':False,'enable_tpu':False,'enable_internet':True,'dataset_sources':[],'competition_sources':[],'kernel_sources':[]}
 for name,obj in [('run.ipynb',nb),('kernel-metadata.json',meta),('launch_args.json',aa)]: (dest/name).write_text(json.dumps(obj,indent=2),encoding='utf-8')
 records.append({'id':meta['id'],'slug':slug,'seed':0,'alpha_global':v['alpha'],'ent_start':.03,'ent_end':v['ent'],'horizon':500,'timesteps':10000000,'map_seed':2026,'source':'final_runs/latest/static_7x7/seed_0'})
(ROOT/'reports'/'final7_single_parameter_ablation').mkdir(exist_ok=True)
(ROOT/'reports'/'final7_single_parameter_ablation'/'batch.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
print(json.dumps(records,indent=2))
