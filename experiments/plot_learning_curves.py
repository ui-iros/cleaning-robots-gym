"""Plot validation learning curves for active runs, without changing raw logs."""
from pathlib import Path
import csv
import json
import re
from zipfile import ZipFile, ZIP_DEFLATED
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'reports' / 'learning_curves'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def generate(folder, number):
    result = read(folder/'results.json')
    manifest = read(folder/'manifest.json')
    cfg = result['config']
    best = read(folder/'best_checkpoint.json')
    with (folder/'progress_eval.csv').open(encoding='utf-8-sig') as f:
        history = list(csv.DictReader(f))
    assert history, f'No validation history: {folder}'
    static = 'success_rate' in history[0]
    horizon = cfg['max_steps']
    objective = 'average' if 'differential' in manifest.get('optimizer_objective','').lower() else 'discounted'
    grid = cfg['grid_size']
    source = (folder/'source_snapshot.py').read_text(encoding='utf-8-sig')
    lr = re.search(r'learning_rate\s*=\s*([\deE.\-]+)',source)
    title = f"{'Static' if static else 'Dynamic'} {grid} x {grid} | {objective.capitalize()}"
    x = [float(row['timesteps'])/1e6 for row in history]
    panels = [
        ('success_rate' if static else 'mean_normalized_dirt',100,
         'All-clean success rate (%)' if static else 'Mean dirt (% maximum capacity)',
         'Higher is better' if static else 'Lower is better'),
        ('mean_depletions',1000/horizon,'Battery depletions / 1,000 steps','Lower is better'),
        ('mean_reward',1,'Total reward per episode (raw)','Higher is better within this run'),
        ('mean_final_dirt' if static else 'mean_near_clean_cell_fraction',1 if static else 100,
         'Final dirt (total units)' if static else 'Near-clean cells (%)',
         'Lower is better' if static else 'Higher is better; NOT all-clean success'),
    ]
    fig, axes = plt.subplots(2,2,figsize=(13,12),facecolor='#f4f7fb')
    fig.subplots_adjust(left=.09,right=.96,top=.74,bottom=.20,hspace=.53,wspace=.32)
    fig.text(.09,.95,title,fontsize=25,weight='bold',color='#15324f')
    fig.text(.09,.916,'LEARNING CURVES | policy evaluated during training',fontsize=14,color='#36556f')
    info = (f"Training: {result['actual_timesteps']:,} transitions | horizon {horizon:,} | LR {lr.group(1) if lr else '?'}\n"
            f"Reward: {cfg['reward_mode']} | Stay cost {cfg['stay_cost']:g} | training seed {manifest['arguments']['seed']}\n"
            f"Validation: {history[0]['episodes']} episodes/checkpoint, sampled policy | local observation, no memory\n"
            f"Selected best checkpoint: {best['timesteps']:,} transitions")
    fig.text(.09,.885,info,fontsize=12,va='top',linespacing=1.6)
    for ax,(key,factor,label,hint) in zip(axes.flat,panels):
        y = [float(row[key])*factor for row in history]
        ax.plot(x,y,color='#187c9b',lw=1.6,label='Raw validation mean')
        ax.axvline(best['timesteps']/1e6,color='#d07a21',ls='--',lw=1.4,label='Selected checkpoint')
        ax.set_title(label+'\n'+hint,fontsize=12,loc='left',pad=10)
        ax.set_xlabel('Training transitions (millions)',fontsize=11)
        ax.grid(alpha=.18)
        ax.spines[['top','right']].set_visible(False)
        if key != 'mean_reward':
            ax.set_ylim(bottom=0)
        if key in ('success_rate','mean_near_clean_cell_fraction'):
            ax.set_ylim(0,105)
        ax.legend(fontsize=9,loc='best')
    test = result['evaluations']['best_sampled']
    headline = (f"Best sampled test: {test['successes']}/{test['episodes']} all-clean" if static else
                f"Best sampled test: mean dirt {100*test['mean_normalized_dirt']:.2f}% | near-clean {100*test['mean_near_clean_cell_fraction']:.2f}%")
    foot = (headline + f" | depletions/1,000 steps {test['mean_depletions']*1000/horizon:.3f}\n"
            'Curves use validation episodes, not test episodes. Raw means; no smoothing or confidence bands.\n'
            'One training seed. The selected checkpoint follows the saved multi-metric selection rule.\n'
            'Reward is the environment reward before average-reward centering; do not compare across reward formulas.')
    if not static:
        foot += f"\nNear-clean: dirt <= {cfg['near_clean_fraction']*cfg['dmax']:.2f}/cell. Average uses experimental differential PPO."
    fig.text(.09,.055,foot,fontsize=10.5,linespacing=1.6,color='#36556f')
    dest = OUT/f'{number:02d}_{"static" if static else "dynamic"}_{grid}x{grid}_{objective}.png'
    fig.savefig(dest,dpi=180,facecolor=fig.get_facecolor())
    plt.close(fig)
    return dest


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    runs = sorted((ROOT/'logs/stage1_static_discrete_deterministic').rglob('results.json'))
    dynamic = list((ROOT/'logs/stage2_dynamic_stochastic_continuous').rglob('results.json'))
    dynamic.sort(key=lambda p:(read(p)['config']['grid_size'],read(p)['config']['reward_mode']!='progress'))
    runs += dynamic
    outputs = [generate(p.parent,i) for i,p in enumerate(runs,1)]
    guide = OUT/'README.txt'
    guide.write_text('Learning curves dari validasi berkala selama training.\n'
                     'Static: SR dan final dirt. Dynamic: mean dirt dan near-clean cells.\n'
                     'Keduanya juga menampilkan baterai habis dan raw reward per langkah.\n'
                     'Reward total = mean reward episode langsung dari log; tidak dibagi horizon.\n'
                     'Garis oranye = checkpoint terpilih dari aturan validasi yang tersimpan.\n'
                     'Tidak memakai smoothing; fluktuasi ditampilkan apa adanya.\n'
                     'Satu training seed: belum mengukur variasi antar-training seed.\n'
                     'Reward discounted/progress dan average/remaining tidak dibandingkan langsung.\n'
                     'Regenerasi: python experiments/plot_learning_curves.py\n\nSumber:\n'+
                     '\n'.join(str(p.parent.relative_to(ROOT)) for p in runs),encoding='utf-8')
    with ZipFile(OUT.with_suffix('.zip'),'w',ZIP_DEFLATED) as archive:
        for file in outputs+[guide]: archive.write(file,file.name)
    print('\n'.join(str(p) for p in outputs))


if __name__ == '__main__':
    main()
