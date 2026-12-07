"""Credit-assignment and critic-scale pilots, matched across grid sizes."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent
# Reuse packaging, baseline task settings, and checkpoint implementation.
builder=(ROOT/'prepare_scale_cost_exploration.py').read_text()
start=builder.index('variants=');end=builder.index('jobs=[]')
builder=builder[:start]+"variants=[(tag,{},.01) for tag in ('lambda1','credit999','creditlong','scale003','scale003long')]\n"+builder[end:]
builder=builder.replace('costexp','credit')
needle="        folder=ROOT/'kaggle'/slug;folder.mkdir(exist_ok=False)"
replacement="""        def setarg(key,value):
            args[args.index(key)+1]=str(value)
        if variant=='lambda1':setarg('--gae-lambda',1.)
        if variant in ('credit999','creditlong','scale003long'):
            setarg('--gamma',.999);setarg('--gae-lambda',.999)
        if variant in ('creditlong','scale003long'):setarg('--rollout-steps',1024)
        if variant in ('scale003','scale003long'):setarg('--reward-scale',.003)
        folder=ROOT/'kaggle'/slug;folder.mkdir(exist_ok=False)"""
assert needle in builder
builder=builder.replace(needle,replacement)
builder=builder.replace('config_change=change,final_entropy=entropy)',"config_change=change,final_entropy=entropy,ppo_changes={k:args[args.index(k)+1] for k in ('--gamma','--gae-lambda','--rollout-steps','--reward-scale')})")
exec(compile(builder,'credit_builder','exec'),dict(__file__=__file__))
