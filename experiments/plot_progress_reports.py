"""Generate phone-readable, evidence-based reports from immutable run logs."""
from pathlib import Path
import csv
import json
import re
import textwrap
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'reports'/'laporan_baseline_terpilih'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.titlesize':14,
                     'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False})

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def rows(path):
    if not path.exists(): return []
    with path.open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))

def report(folder):
    result=read(folder/'results.json'); manifest=read(folder/'manifest.json')
    ev=result.get('evaluations',{}); best=ev.get('best_sampled')
    if not best:return None
    cfg=result['config']; static='success_rate' in best
    hist=rows(folder/'progress_eval.csv'); checkpoint=read(folder/'best_checkpoint.json')
    data=rows(folder/'test_best_sampled.csv'); source=(folder/'source_snapshot.py').read_text(encoding='utf-8-sig')
    lr=re.search(r'learning_rate=([\deE.\-]+)',source)
    lr=lr.group(1) if lr else 'see manifest'
    actual=result.get('actual_timesteps',0); horizon=cfg['max_steps']; n=best['episodes']
    differential='differential' in manifest.get('optimizer_objective','').lower()
    objective='Differential PPO (experimental)' if differential else 'Discounted PPO'
    p=cfg.get('dirt_spawn_probability',1); cd=cfg.get('dirt_cooldown_steps',0)
    scenario='Static discrete' if static else 'Cooldown' if cd else 'Rare dirt' if p<.05 else 'Dynamic baseline' if p<1 else 'Every-step dirt'
    title=f"{cfg['grid_size']} x {cfg['grid_size']} | {scenario}"
    fig=plt.figure(figsize=(13,16),facecolor='#f4f7fb')
    gs=fig.add_gridspec(4,2,height_ratios=[1.1,2,2,1.05],hspace=.58,wspace=.35,
                          left=.09,right=.95,bottom=.08,top=.92)
    fig.suptitle(title,x=.09,y=.97,ha='left',fontsize=25,fontweight='bold',color='#15324f')
    fig.text(.09,.941,objective+' | '+cfg.get('reward_mode','?')+' global reward',fontsize=15,color='#36556f')
    ax=fig.add_subplot(gs[0,:]);ax.axis('off')
    info=(f"TRAINING  {actual:,} transitions  |  best checkpoint {checkpoint.get('timesteps',0):,}\n"
          f"Horizon {horizon:,}  |  learning rate {lr}  |  seed {manifest['arguments'].get('seed','?')}  |  Stay cost {cfg.get('stay_cost','?')}\n"
          f"TEST  {n} episodes per policy mode  |  best selected on validation  |  local observation, no policy memory/masks")
    if not static:info+=f"\nDirt event probability {p:g}/cell/step  |  increment {cfg.get('dirt_increment')}  |  cooldown {cd}  |  alpha global {cfg.get('alpha_global')}"
    ax.text(0,1,info,va='top',linespacing=1.7,fontsize=12,
            bbox=dict(boxstyle='round,pad=.8',facecolor='white',edgecolor='#d8e1eb'))
    for col,(key,label,factor) in enumerate([
        ('success_rate' if static else 'mean_normalized_dirt',
         'Validation: all-clean success (%)' if static else 'Validation: mean dirt (% capacity)',100),
        ('mean_depletions','Validation: depletions / 1,000 steps',1000/horizon)]):
        ax=fig.add_subplot(gs[1,col]);ax.set_facecolor('white')
        xx=[float(r['timesteps'])/1e6 for r in hist];yy=[float(r[key])*factor for r in hist]
        ax.plot(xx,yy,color='#187c9b',lw=1.6)
        bx=checkpoint.get('timesteps',0)/1e6
        ax.axvline(bx,color='#d07a21',ls='--',lw=1.5,label='Selected best')
        ax.set(title=label,xlabel='Training transitions (millions)');ax.grid(alpha=.18)
        ax.set_ylim(bottom=0)
        if static and col==0:ax.set_ylim(0,105)
        ax.legend(fontsize=10)
    modes=[k for k in ['best_sampled','best_argmax','last_sampled','last_argmax'] if k in ev]
    labels=[k.replace('_','\n') for k in modes];colors=['#187c9b','#74b8c7','#71859c','#bdcad7'][:len(modes)]
    ax=fig.add_subplot(gs[2,0]);ax.set_facecolor('white')
    metric='success_rate' if static else 'mean_normalized_dirt'
    vals=[100*ev[k][metric] for k in modes]
    bars=ax.bar(labels,vals,color=colors,width=.65)
    ax.bar_label(bars,labels=[f'{v:.1f}%' for v in vals],padding=4,fontsize=11)
    ax.set_title('Test: success (%) - higher is better' if static else 'Test: mean dirt (%) - lower is better',fontsize=13)
    ax.set_ylim(0,110 if static else max(1,max(vals)*1.28));ax.grid(axis='y',alpha=.15)
    ax=fig.add_subplot(gs[2,1]);ax.set_facecolor('white')
    vals=[ev[k]['mean_depletions']*1000/horizon for k in modes]
    bars=ax.bar(labels,vals,color=colors,width=.65)
    ax.bar_label(bars,labels=[f'{v:.3f}' for v in vals],padding=4,fontsize=11)
    ax.set(title='Test: depletions / 1,000 steps');ax.set_ylim(0,max(.05,max(vals)*1.28));ax.grid(axis='y',alpha=.15)
    ax=fig.add_subplot(gs[3,:]);ax.axis('off')
    total=sum(float(r['steps']) for r in data) or 1
    actions={a:100*sum(float(r.get(a,0)) for r in data)/total for a in ['N','S','E','W','Clean','Charge','Stay']}
    moves=sum(actions[a] for a in ['N','S','E','W'])
    if static:
        headline=f"BEST SAMPLED: {best['successes']}/{n} all-clean | final dirt {best['mean_final_dirt']:.3f}"
        summary=f"Success without depletion: {100*best['depletion_free_success_rate']:.1f}%."
        if ev.get('best_argmax',{}).get('success_rate',1)<best['success_rate']:
            summary+=' Argmax performs worse; sampling dependence must be reported.'
    else:
        headline=f"BEST SAMPLED: mean dirt {100*best['mean_normalized_dirt']:.2f}% | near-clean cells {100*best['mean_near_clean_cell_fraction']:.2f}%"
        summary=f"Near-clean means dirt <= {cfg.get('near_clean_fraction',.05)*cfg['dmax']:.2f}/cell. These percentages are NOT all-clean success rates."
    actiontext=f"Actions: Move {moves:.1f}% | Clean {actions['Clean']:.1f}% | Charge {actions['Charge']:.1f}% | Stay {actions['Stay']:.1f}%"
    ax.text(0,1,headline+'\n'+textwrap.fill(summary,100)+'\n'+actiontext,
            va='top',linespacing=1.65,fontsize=12,color='#15324f')
    tag=re.sub(r'[^A-Za-z0-9_.-]+','_',folder.name)
    grid=f"{cfg['grid_size']}x{cfg['grid_size']}";group='static' if static else 'dynamic'
    dest=OUT/group/grid;dest.mkdir(parents=True,exist_ok=True)
    rel=folder.relative_to(ROOT)
    fig.text(.09,.043,'One training seed: descriptive results, not a robustness guarantee.\n'+
             '\n'.join(textwrap.wrap('Source: '+str(rel),115)),fontsize=8.5,color='#536576',va='bottom')
    path=dest/(tag+'.png');fig.savefig(path,dpi=150,facecolor=fig.get_facecolor());plt.close(fig)
    return path

def overview():
    folders=sorted((ROOT/'logs/stage2_dynamic_stochastic_continuous/7x7').glob('*/results.json'))
    records=[]
    for file in folders:
        r=read(file); c=r['config']; b=r.get('evaluations',{}).get('best_sampled')
        if not b:continue
        m=read(file.parent/'manifest.json')
        objective='Average*' if 'differential' in m.get('optimizer_objective','').lower() else 'Discounted'
        scenario='Cooldown' if c.get('dirt_cooldown_steps',0) else 'Rare' if c.get('dirt_spawn_probability',1)<.05 else 'Baseline'
        records.append((scenario+' / '+objective,100*b['mean_normalized_dirt'],b['mean_depletions']*1000/c['max_steps']))
    fig,axes=plt.subplots(2,1,figsize=(11,12),facecolor='#f4f7fb')
    fig.subplots_adjust(left=.30,right=.90,top=.80,bottom=.16,hspace=.36)
    fig.suptitle('Dynamic 7 x 7 | Discounted vs Average',y=.96,fontsize=21,fontweight='bold',color='#15324f')
    fig.text(.07,.88,'Best checkpoint; evaluasi policy sampled, 100 episode/run\n10 juta steps | horizon 2.000 | LR 1e-4 | Stay 0 | seed 123\nBaseline: peluang dirt 0,05/sel/langkah; tanpa cooldown',fontsize=12,linespacing=1.6)
    for ax,index,title in zip(axes,[1,2],['Rata-rata dirt (% kapasitas) - lebih rendah lebih baik','Baterai habis / 1.000 steps - lebih rendah lebih baik']):
        vals=[r[index] for r in records]
        bars=ax.barh([r[0] for r in records],vals,color=['#187c9b' if 'Discounted' in r[0] else '#d59445' for r in records])
        ax.bar_label(bars,labels=[f'{v:.2f}' if index==1 else f'{v:.3f}' for v in vals],padding=5)
        ax.invert_yaxis();ax.set_xlim(0,max(vals)*1.25);ax.set_title(title,fontsize=13,pad=12);ax.grid(axis='x',alpha=.15)
    fig.text(.07,.05,'Discounted memakai reward progress; Average memakai reward remaining.\nObjective dan rumus reward berubah bersama. Dirt rendah bukan SR 100%.\n*Average: implementasi differential PPO eksperimental. Seluruh hasil satu training seed.\nHasil deskriptif; validasi multi-seed masih diperlukan.',fontsize=11,linespacing=1.5,color='#36556f')
    fig.savefig(OUT/'00_dynamic_comparison.png',dpi=150);plt.close(fig)

if __name__=='__main__':
    found=0
    for root in [ROOT/'logs/stage1_static_discrete_deterministic',ROOT/'logs/stage2_dynamic_stochastic_continuous']:
        for file in sorted(root.rglob('results.json')):
            if 'smoke' in str(file) or file.parent.name.endswith('h32_0.002m'):continue
            path=report(file.parent)
            if path:print(path);found+=1
    print(f'Generated {found} reports')
    overview()
