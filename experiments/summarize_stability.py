"""Summarize last-model traces separately from training-time evaluations."""
import csv
import json
import argparse
from pathlib import Path
parser=argparse.ArgumentParser()
parser.add_argument('--batch',choices=['scale_stability','scale_costexp','scale_coveragecurriculum','scale_credit'],default='scale_stability')
args=parser.parse_args()
root=Path(__file__).resolve().parent
jobs=json.loads((root/'reports'/args.batch/'batch.json').read_text())
records=[]
for j in jobs:
    paths=list((root/'logs/kaggle'/args.batch/j['id'].split('/')[1]).rglob('results.json'))
    if not paths:continue
    p=paths[0].parent;r=json.loads(paths[0].read_text())
    index=p/'checkpoints/index.json'
    cps=json.loads(index.read_text()) if index.exists() else []
    rows=list(csv.DictReader((p/'policy_eval.csv').open()))
    rec=dict(j,hours=r['training_seconds']/3600,final=r['final_policy'],checkpoints=len(cps),
             checkpoint_files_present=all((p/'checkpoints'/x['file']).exists() for x in cps),
             full_clean_recordings=sum(float(x['remaining_dirt'])==0 for x in rows),
             best_recorded=min(rows,key=lambda x:float(x['remaining_dirt'])),tail=rows[-5:])
    for condition in ('native','standard_b100'):
        f=p/f'final_trace_{condition}.json'
        rec[condition]=json.loads(f.read_text()) if f.exists() else None
    records.append(rec)
(root/'reports'/args.batch/'results_summary.json').write_text(json.dumps(records,indent=2))
for r in records:
    t=r['standard_b100'] or {}
    print(json.dumps(dict(grid=r['grid'],variant=r['variant'],hours=round(r['hours'],2),checkpoints=r['checkpoints'],
                         complete=r['checkpoint_files_present'],standard=t,native=r['native'],best=r['best_recorded'],tail=r['tail'])))
