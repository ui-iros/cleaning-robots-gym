from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'logs'/'kaggle'/'stage2_7x7_c1_downloads_15m'
OUT=ROOT/'reports'/'stage2_c1_7x7_15m'
OUT.mkdir(parents=True,exist_ok=True)
fig,ax=plt.subplots(2,1,figsize=(11,7),sharex=True,constrained_layout=True)
colors=plt.cm.tab10(np.linspace(0,1,10))
for seed,color in zip(range(10),colors):
    d=next((BASE/f'seed{seed}'/'stage2'/'7x7').glob('*'))
    rows=list(csv.DictReader((d/'learning_curve.csv').open(encoding='utf-8')))
    x=np.array([int(r['timesteps']) for r in rows]); total=np.array([float(r['total_reward']) for r in rows]); mean=np.array([float(r['mean_reward']) for r in rows])
    ax[0].plot(x,total,color=color,alpha=.12,linewidth=.35)
    ax[1].plot(x,mean,color=color,linewidth=1,label=f'Seed {seed}')
ax[0].set_title('Stage 2 C1 7 x 7: ten training seeds, 15M transitions')
ax[0].set_ylabel('Episode total reward'); ax[1].set_ylabel('Mean reward (last 100)'); ax[1].set_xlabel('Training transitions'); ax[1].legend(ncol=5,fontsize=8,loc='lower right')
for a in ax: a.grid(alpha=.2); a.ticklabel_format(style='sci',axis='x',scilimits=(6,6))
fig.savefig(OUT/'stage2_c1_7x7_10seed_15m_learning_curves.png',dpi=180)
