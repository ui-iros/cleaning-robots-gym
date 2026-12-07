"""Matched fine-tuning energy-budget and discount pilots from archived last model."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent
builder=(ROOT/'prepare_finetune50.py').read_text()
builder=builder.replace('for prob in (0.,.1):','for prob in (.5,.25):')
builder=builder.replace("for lr in ('0.00001','0.00003'):","for lr in ('0.00001','0.00003'):")
builder=builder.replace("slug=f's1-50x50-ft-p{int(prob*100)}-lr{1 if lr==\"0.00001\" else 3}-s0-5m'", "slug=f's1-50x50-energy{int(prob*100)}-g{995 if lr==\"0.00001\" else 999}-s0-5m'")
builder=builder.replace("owner='chevin77' if prob==0 else 'moochy'", "owner='chevin77' if prob==.5 else 'moochy'")
builder=builder.replace("cfg={**base,'max_steps':10000,'replay_probability':prob}","cfg={**base,'max_steps':10000,'replay_probability':0., **{k:[x*prob for x in base[k]] for k in ('move_energy','clean_energy','stay_energy')}}")
builder=builder.replace("'--gamma','.995'", "'--gamma','.995' if lr=='0.00001' else '.999'")
builder=builder.replace("'--learning-rate',lr", "'--learning-rate','.00001'")
builder=builder.replace("curriculum_probability=prob,learning_rate=float(lr)","energy_factor=prob,gamma=.995 if lr=='0.00001' else .999,learning_rate=.00001")
builder=builder.replace("/working/finetune50", "/working/energy_finetune").replace("ROOT/'reports/finetune50'", "ROOT/'reports/energy_finetune'")
exec(compile(builder,'energy_builder','exec'),dict(__file__=__file__))
