"""Reuse validated packaging, with eight matched variants from the eight-dirt parent."""
from pathlib import Path
root=Path(__file__).resolve().parent
source=(root/'prepare_branch_bottleneck_runs.py').read_text()
start=source.index('variants={'); end=source.index('\njobs=[]',start)
variants={
 'lowconst':{'--learning-rate':'.0000003','--final-learning-rate':'.0000003'},
 'lowdecay':{'--learning-rate':'.0000003','--final-learning-rate':'.00000003'},
 'ent003':{'--final-ent-coef':'.003'},
 'ent001':{'--final-ent-coef':'.001'},
 'roll1024':{'--rollout-steps':'1024'},
 'lambda1':{'--gae-lambda':'1.0'},
 'gamma998':{'--gamma':'.998'},
 'noreplay':{},
}
source=source[:start]+'variants='+repr(variants)+source[end:]
source=source.replace("base=root/'kaggle/s1-50x50-branchpoint-branch-s0-5m'", "base=root/'kaggle/s1-50x50-bneck-entropy01-s0-5m'")
source=source.replace("logs/kaggle/lowbattery_curriculum/p5", "logs/kaggle/bottleneck/entropy01")
source=source.replace("s1-50x50-bneck-{label}-s0-5m", "s1-50x50-fast8-{label}-s0-5m")
source=source.replace("/kaggle/working/bottleneck", "/kaggle/working/fastbatch")
source=source.replace("reports/bottleneck", "reports/fastbatch")
source=source.replace("moochy/s1-50x50-branchpoint-branch-s0-5m", "moochy/s1-50x50-entropy01-cont-s0-5m")
# Existing source already records branch probabilities.
a=source.index('    # Record diagnostic');b=source.index("    compile(src",a)
source=source[:a]+"    src=src.replace('parent_training_steps=25003648','parent_training_steps=30004864')\n"+source[b:]
exec(compile(source,str(root/'prepare_branch_bottleneck_runs.py'),'exec'))
