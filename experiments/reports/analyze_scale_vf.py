import csv,json,statistics
from pathlib import Path
root=Path(__file__).resolve().parents[1]
rows=[]
for p in sorted((root/'logs/kaggle/scale_vf').rglob('results.json')):
 d=json.loads(p.read_text());folder=p.parent
 row=dict(run=folder.name,results=d)
 for name in ('scale_vf_protocol','final_trace_standard_b100','final_trace_extended30k_b100'):
  q=folder/(name+'.json')
  if q.exists():row[name]=json.loads(q.read_text())
 for name in ('policy_eval','critic_diagnostics'):
  q=folder/(name+'.csv')
  if q.exists():
   with q.open() as f:data=list(csv.DictReader(f))
   row[name]=data if name=='policy_eval' else data[-2:]
 q=folder/'gradient.jsonl'
 if q.exists():
  data=[json.loads(s) for s in q.read_text().splitlines() if s.strip()]
  row['gradients']=dict(updates=len(data),mean={k:statistics.mean(r[k] for r in data) for k in ('actor_norm','critic_norm','clip_factor')},median_clip=statistics.median(r['clip_factor'] for r in data),first=data[0],last=data[-1])
 row['checkpoints_downloaded']=len(list(folder.rglob('checkpoint_*.zip')))
 rows.append(row)
(root/'reports/scale_vf/results_summary.json').write_text(json.dumps(rows,indent=2))
for r in rows:
 print(r['run'], 'final',r['results']['final_policy'],'minutes',r['results']['training_seconds']/60)
 print('extended',r.get('final_trace_extended30k_b100'))
 print('grad',r.get('gradients'))
 print('eval',[(x['timesteps'],x['remaining_dirt']) for x in r.get('policy_eval',[])])
