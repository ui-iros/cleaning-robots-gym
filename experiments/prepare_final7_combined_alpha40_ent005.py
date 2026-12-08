import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'logs/final_runs/latest/static_7x7/seed_0'
SRC=(BASE/'source_snapshot.py').read_text(encoding='utf-8')
slug='s1-7x7-latest-alpha40-entend005-seed0'
args=['--grid','7','--horizon','500','--timesteps','10000000','--seed','0','--map-seed','2026','--n-envs','8','--threads','1','--gae-lambda','.995','--reward-scale','.01','--eval-freq','50000','--mean-window','100','--learning-rate','.0001','--final-learning-rate','.000001','--lr-decay-fraction','1','--ent-coef','.03','--final-ent-coef','.005','--entropy-decay-fraction','1','--stay-cost','0','--move-cost','.005','--blocked-move-penalty','0','--away-charge-penalty','5','--reward-mode','remaining','--alpha-global','40','--remaining-exponent','1','--global-completion-bonus','0','--observation-mode','local','--stagnation-beta','0','--stagnation-cap','50','--run-name',slug,'--output-root','/kaggle/working/stage1_alpha_entropy_combined']
cell="from pathlib import Path\nsource=Path('/kaggle/working/train.py')\nsource.write_text("+repr(SRC)+",encoding='utf-8')\nimport subprocess,sys\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\nsubprocess.run([sys.executable,'-u',str(source)]+"+repr(args)+",check=True)\n"
nb={'cells':[{'cell_type':'markdown','metadata':{},'source':['# Stage 1 7x7 combined alpha and entropy, seed 0\n','Compared with final_runs/latest/static_7x7/seed_0, alpha_global=40 and final entropy=0.005; all other settings held fixed.']},{'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':cell.splitlines(True)}],'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'nbformat':4,'nbformat_minor':5}
meta={'id':f'moochy/{slug}','title':slug,'code_file':'run.ipynb','language':'python','kernel_type':'notebook','is_private':True,'enable_gpu':False,'enable_tpu':False,'enable_internet':True,'dataset_sources':[],'competition_sources':[],'kernel_sources':[]}
dest=ROOT/'kaggle'/slug;dest.mkdir(exist_ok=True)
for name,obj in [('run.ipynb',nb),('kernel-metadata.json',meta),('launch_args.json',args)]: (dest/name).write_text(json.dumps(obj,indent=2),encoding='utf-8')
print(json.dumps({'id':meta['id'],'alpha_global':40,'ent_start':.03,'ent_end':.005,'horizon':500,'timesteps':10000000,'seed':0},indent=2))
