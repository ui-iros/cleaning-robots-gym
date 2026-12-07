"""Matched small-update continuation from six-dirt last model."""
from pathlib import Path
root=Path(__file__).resolve().parent
src=(root/'prepare_branchpoint_runs.py').read_text()
src=src.replace('kaggle/s1-50x50-p5next-control-s0-5m','kaggle/s1-50x50-fast8-ent001-s0-5m')
src=src.replace('logs/kaggle/lowbattery_curriculum/p5','logs/kaggle/fastbatch/ent001')
src=src.replace('reports/lowbattery_curriculum/p5_missed_branches.json','reports/fastbatch/six_cells.json')
src=src.replace("wanted = {r['step']-1:r for r in diagnosis['rows']}","wanted = {r['step']-1:r for r in diagnosis['encounters'] if r['distance']==1}")
src=src.replace("        np.testing.assert_allclose(e._obs(), row['observation'], atol=1e-7)","        assert abs(e.battery-row['battery'])<1e-8")
src=src.replace('assert len(states)==10','assert len(states)==4')
src=src.replace('s1-50x50-branchpoint-{label}-s0-5m','s1-50x50-sixbranch-{label}-s0-5m')
src=src.replace('/kaggle/working/branchpoint','/kaggle/working/sixbranch')
src=src.replace('reports/branchpoint','reports/sixbranch')
src=src.replace('    src=source',"    src=source.replace('parent_training_steps=30004864','parent_training_steps=35006080')")
needle="    args[args.index('--run-name')+1]=slug"
src=src.replace(needle,"    args[args.index('--learning-rate')+1]='.0000003'\n    args[args.index('--final-learning-rate')+1]='.00000003'\n    args[args.index('--ent-coef')+1]='.001'\n    args[args.index('--final-ent-coef')+1]='.001'\n"+needle)
exec(compile(src,str(root/'prepare_branchpoint_runs.py'),'exec'))
