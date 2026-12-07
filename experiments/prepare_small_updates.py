"""Four small-update pilots; same parent, energy, reward and evaluation protocol."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent
b=(ROOT/'prepare_finetune50.py').read_text()
b=b.replace('jobs=[]','template_source=source\njobs=[]')
b=b.replace('for prob in (0.,.1):','for prob in (1,2):')
b=b.replace("for lr in ('0.00001','0.00003'):","for lr in ('0.000001','0.000003'):\n  source=template_source.replace('n_epochs=4',f'n_epochs={prob}')")
b=b.replace("slug=f's1-50x50-ft-p{int(prob*100)}-lr{1 if lr==\"0.00001\" else 3}-s0-5m'", "slug=f's1-50x50-small-e{prob}-lr{1 if lr==\"0.000001\" else 3}-s0-5m'")
b=b.replace("owner='chevin77' if prob==0 else 'moochy'", "owner='chevin77' if prob==1 else 'moochy'")
b=b.replace("cfg={**base,'max_steps':10000,'replay_probability':prob}","cfg={**base,'max_steps':10000,'replay_probability':0.,**{k:[x*.5 for x in base[k]] for k in ('move_energy','clean_energy','stay_energy')}}")
b=b.replace("'--final-learning-rate','.000001'","'--final-learning-rate','.0000003'")
b=b.replace("'--checkpoint-freq','1000000'","'--checkpoint-freq','500000'")
b=b.replace('curriculum_probability=prob,learning_rate=float(lr)','epochs=prob,energy_factor=.5,learning_rate=float(lr)')
b=b.replace('/working/finetune50','/working/small_updates').replace("ROOT/'reports/finetune50'","ROOT/'reports/small_updates'")
exec(compile(b,'small_updates_builder','exec'),dict(__file__=__file__))
