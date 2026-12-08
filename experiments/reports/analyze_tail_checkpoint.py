import csv,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
rows=[]
for p in sorted((root/'logs/kaggle/tail_checkpoint').rglob('results.json')):
 d=json.loads(p.read_text());f=d['final_policy'];folder=p.parent
 row=dict(run=folder.name,steps=d.get('actual_timesteps'),minutes=d.get('training_seconds',0)/60,final=f)
 for name in ('standard_b100','extended_b100','extended30k_b100'):
  q=folder/f'final_trace_{name}.json'
  if q.exists():row[name]=json.loads(q.read_text())
 q=folder/'policy_eval.csv'
 if q.exists():
  with q.open() as h:hist=list(csv.DictReader(h))
  row['evaluations']=[{k:r[k] for k in ('timesteps','remaining_dirt','depletions') if k in r} for r in hist]
 rows.append(row)
out=root/'reports/tail_checkpoint/results_summary.json';out.write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
