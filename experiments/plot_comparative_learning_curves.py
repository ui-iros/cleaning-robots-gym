"""Create readable learning-curve comparisons across the four primary runs."""
from pathlib import Path
import csv
import json
import textwrap
from zipfile import ZipFile, ZIP_DEFLATED
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'reports'/'comparative_learning_curves'
RUNS = [
    ('Static 4 x 4', ROOT/'logs/stage1_static_discrete_deterministic/4x4', 'static'),
    ('Static 7 x 7', ROOT/'logs/stage1_static_discrete_deterministic/7x7', 'static'),
    ('Dynamic 4 x 4', ROOT/'logs/stage2_dynamic_stochastic_continuous/4x4', 'dynamic'),
    ('Dynamic 7 x 7', ROOT/'logs/stage2_dynamic_stochastic_continuous/7x7/discounted_progress_baseline_p0.05_cd0_stay0_a10_lr1e-4_h2000_10m', 'dynamic'),
]


def load(label, folder, kind):
    with (folder/'progress_eval.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    result=json.loads((folder/'results.json').read_text(encoding='utf-8-sig'))
    best=json.loads((folder/'best_checkpoint.json').read_text(encoding='utf-8-sig'))
    return dict(label=label,folder=folder,kind=kind,rows=rows,result=result,best=best,
                x=[float(r['timesteps'])/1e6 for r in rows],horizon=result['config']['max_steps'])


DATA=[load(*run) for run in RUNS]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':14,
                     'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False})


def base(title, subtitle):
    fig,axs=plt.subplots(2,2,figsize=(13,11),facecolor='#f4f7fb')
    fig.subplots_adjust(left=.10,right=.96,top=.80,bottom=.15,hspace=.62,wspace=.30)
    fig.suptitle(title,y=.965,fontsize=23,fontweight='bold',color='#15324f')
    fig.text(.5,.915,subtitle,ha='center',fontsize=11.5,color='#36556f')
    return fig,axs


def panel(ax,d,key,factor,ylabel,hint,percent=False):
    y=[float(r[key])*factor for r in d['rows']]
    ax.plot(d['x'],y,color='#167a93',lw=2.0,label='Validation mean')
    ax.axvline(d['best']['timesteps']/1e6,color='#d47b22',ls='--',lw=1.8,label='Selected checkpoint')
    ax.set_title(d['label'],loc='left',y=1.10,pad=0,color='#15324f')
    ax.set_xlabel('Training transitions (millions)')
    ax.set_ylabel(ylabel)
    ax.grid(alpha=.20)
    ax.legend(fontsize=8.5,loc='best')
    ax.text(.01,1.02,hint,transform=ax.transAxes,fontsize=9,color='#536576',va='bottom')
    if key!='mean_reward': ax.set_ylim(bottom=0)
    if percent: ax.set_ylim(0,105)
    ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}' if key=='mean_reward' else '{x:g}'))


def save(fig,name,foot):
    fig.text(.10,.045,textwrap.fill(foot,170),fontsize=9.5,color='#36556f',linespacing=1.45)
    path=OUT/name; fig.savefig(path,dpi=180,facecolor=fig.get_facecolor()); plt.close(fig); return path


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    outputs=[]
    fig,axs=base('PPO Learning Curves  Total Episode Reward',
                 'Four primary runs  |  raw validation mean per episode  |  no scaling, clipping, or smoothing')
    for ax,d in zip(axs.flat,DATA): panel(ax,d,'mean_reward',1,'Total reward per episode','Higher is better within this run')
    outputs.append(save(fig,'01_total_episode_reward.png',
        'Reward magnitude is not directly comparable across all panels because the reward laws differ between runs. Compare convergence shape within each panel.'))

    fig,axs=base('PPO Learning Curves  Task Performance',
                 'Static uses all-clean success  |  dynamic uses mean normalized dirt because dirt can reappear')
    for ax,d in zip(axs.flat,DATA):
        if d['kind']=='static': panel(ax,d,'success_rate',100,'All-clean success (%)','Higher is better',True)
        else: panel(ax,d,'mean_normalized_dirt',100,'Mean dirt (% capacity)','Lower is better')
    outputs.append(save(fig,'02_primary_task_performance.png',
        'Static and dynamic y-axes represent different task objectives. Static success requires zero final dirt. Dynamic mean dirt measures maintained cleanliness throughout an ongoing task and is not an all-clean success rate.'))

    fig,axs=base('PPO Learning Curves  Battery Depletion',
                 'Mean depletion events normalized per 1,000 environment steps')
    for ax,d in zip(axs.flat,DATA): panel(ax,d,'mean_depletions',1000/d['horizon'],'Depletions / 1,000 steps','Lower is better')
    outputs.append(save(fig,'03_battery_depletion.png',
        'A low depletion rate indicates better energy management. Checkpoint selection considers depletion together with the task-performance metric; the lowest-dirt checkpoint is therefore not always selected.'))

    fig,axs=base('PPO Learning Curves  Residual Dirt State',
                 'Static shows final dirt units  |  dynamic shows near-clean cell fraction')
    for ax,d in zip(axs.flat,DATA):
        if d['kind']=='static': panel(ax,d,'mean_final_dirt',1,'Final dirt (total units)','Lower is better')
        else: panel(ax,d,'mean_near_clean_cell_fraction',100,'Near-clean cells (%)','Higher is better; not all-clean',True)
    outputs.append(save(fig,'04_residual_dirt_state.png',
        'Near-clean means dirt at or below 0.15 per cell. This threshold is diagnostic only and does not terminate an episode or guarantee that every cell is exactly clean.'))

    with ZipFile(OUT.with_suffix('.zip'),'w',ZIP_DEFLATED) as z:
        for p in outputs:z.write(p,p.name)
    print('\n'.join(str(p) for p in outputs))


if __name__=='__main__': main()
