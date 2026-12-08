"""Build a source-linked local experiment inventory and selected learning curves."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
out = root/'reports/20261207'
out.mkdir(exist_ok=True)
records=[]
for p in sorted((root/'logs/kaggle').rglob('results.json')):
    try:
        d=json.loads(p.read_text(encoding='utf-8'))
        f=d.get('final_policy', {})
        if not f: continue
        records.append(dict(source=str(p.relative_to(root)),run=p.parent.name,
                            transitions=d.get('actual_timesteps'),seconds=d.get('training_seconds'),
                            remaining_dirt=f.get('remaining_dirt'),depletions=f.get('depletions'),
                            reward=f.get('total_reward')))
    except (ValueError, OSError):
        continue
with (out/'experiment_inventory.csv').open('w', newline='',encoding='utf-8') as fh:
    writer=csv.DictWriter(fh,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
groups=[('ent001_multiseed/seed5','Entropy 0.01, continuation seed 5: last = 11 dirt'),
        ('charge_factorial','Critic fast + entropy decay: last = 18 dirt')]
fig,axes=plt.subplots(2,1,figsize=(10,7.2),constrained_layout=True)
for ax,(group,title) in zip(axes,groups):
    choices=list((root/'logs/kaggle'/group).rglob('learning_curve.csv'))
    if group=='charge_factorial': choices=[p for p in choices if 'cfast-edecay' in str(p)]
    p=choices[0]
    with p.open() as fh: data=list(csv.DictReader(fh))
    x=[float(r['timesteps'])/1e6 for r in data]
    ax.plot(x,[float(r['total_reward']) for r in data],color='#83a8cc',alpha=.45,lw=.7,label='Total episode reward')
    ax.plot(x,[float(r['mean_reward']) for r in data],color='#153b65',lw=1.5,label='Logged moving mean')
    ax.set(title=title,xlabel='Additional training transitions (millions)',ylabel='Unscaled reward')
    ax.grid(alpha=.2);ax.legend(loc='best',fontsize=8)
fig.savefig(out/'learning_curves.png',dpi=170)
print(f'Inventory: {len(records)} results; curve saved to {out}')
