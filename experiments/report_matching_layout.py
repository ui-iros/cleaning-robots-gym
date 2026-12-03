import runpy
import matplotlib.pyplot as plt
import pandas as pd
d=runpy.run_path('experiments/report_dec01.py')
for name,files in d['groups'].items():
 if not files: continue
 fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=True)
 for p in files:
  import json
  seed=json.loads((p.parent/'manifest.json').read_text())['arguments']['seed']
  df=pd.read_csv(p)
  axes[0].plot(df.timesteps/1e6,df.total_reward,lw=.4,alpha=.45,label=f'Seed {seed}')
  axes[1].plot(df.timesteps/1e6,df.mean_reward,lw=1,label=f'Seed {seed}')
 axes[0].set_ylabel('Total reward');axes[1].set_ylabel('Moving mean (100 episodes)');axes[1].set_xlabel('Transitions (million)')
 for ax in axes: ax.grid(alpha=.2)
 axes[1].legend(ncol=5,fontsize=8);fig.tight_layout();fig.savefig(d['out']/(name+'_matching.png'),dpi=160);plt.close(fig)
