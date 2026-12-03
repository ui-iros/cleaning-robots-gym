import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
out=root/'reports/20261201';out.mkdir(parents=True,exist_ok=True)
groups={
'static4':list((root/'logs/kaggle/gae0995_h500_check').rglob('learning_curve.csv')),
'static7':list((root/'logs/kaggle/gae0995_h500_final').rglob('learning_curve.csv'))+[next((root/f'logs/kaggle/gae0995_horizon/h500-seed{s}').rglob('learning_curve.csv')) for s in (1,3)],
'dynamic4':list((root/'logs/kaggle/stage2_gae0995').rglob('learning_curve.csv')),
'dynamic7':list((root/'logs/kaggle/stage2_7x7_gae0995').rglob('learning_curve.csv'))}
summary={}
for name,files in groups.items():
 if not files:
  summary[name]=[]
  continue
 fig,axes=plt.subplots((len(files)+1)//2,2,figsize=(11,2.2*((len(files)+1)//2)),squeeze=False)
 rows=[]
 for ax,p in zip(axes.flat,files):
  d=pd.read_csv(p);m=json.loads((p.parent/'manifest.json').read_text());r=json.loads((p.parent/'results.json').read_text());seed=m['arguments']['seed']
  ax.plot(d.timesteps/1e6,d.total_reward,color='#aac9e5',alpha=.5,lw=.4,label='Total reward');ax.plot(d.timesteps/1e6,d.mean_reward,color='#174a78',lw=1,label='Mean 100 episodes');ax.set_title(f'Seed {seed}');ax.set_xlabel('Juta transitions');ax.grid(alpha=.2)
  row=dict(seed=seed,**r.get('final_argmax',r['final_policy']))
  ep=p.parent/'final_argmax_eval.csv'
  if ep.exists():
   ed=pd.read_csv(ep);row['total_invalid_actions']=int(ed.invalid_actions.sum());row['total_bumps']=int(ed.bumps.sum())
  rows.append(row)
 for ax in list(axes.flat)[len(files):]:ax.set_visible(False)
 axes.flat[0].legend(fontsize=7);fig.suptitle(name+' — last model, reward dalam unit asli');fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=150);plt.close(fig);summary[name]=rows
(out/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps({k:[{a:v for a,v in r.items() if a in ['seed','mean_final_dirt','mean_normalized_dirt','mean_depletions','total_invalid_actions','remaining_dirt','depletions']} for r in rows] for k,rows in summary.items()},indent=2))
