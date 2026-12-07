"""Summarize native and standard-condition last-model evaluations separately."""
import csv
import json
from pathlib import Path

root=Path(__file__).resolve().parent
jobs=json.loads((root/'reports/crossscale_followup/batch.json').read_text())
records=[]
for job in jobs:
    paths=list((root/'logs/kaggle/crossscale_followup_v2'/job['id'].split('/')[1]).rglob('results.json'))
    if not paths:continue
    folder=paths[0].parent
    result=json.loads(paths[0].read_text())
    manifest=json.loads((folder/'manifest.json').read_text())
    index_path=folder/'checkpoints/index.json'
    checkpoints=json.loads(index_path.read_text()) if index_path.exists() else []
    rows=list(csv.DictReader((folder/'policy_eval.csv').open()))
    record=dict(job,training_hours=result['training_seconds']/3600,final=result['final_policy'],
        checkpoint_count=len(checkpoints),checkpoint_files_present=all((folder/'checkpoints'/x['file']).exists() for x in checkpoints),
        checkpoint_config=manifest.get('checkpoints'),
        recorded_full_clean_timesteps=[int(x['timesteps']) for x in rows if float(x['remaining_dirt'])==0],
        tail=[{k:x[k] for k in ('timesteps','remaining_dirt','depletions')} for x in rows[-5:]])
    for condition in ('native','standard_b100'):
        p=folder/f'final_trace_{condition}.json'
        record[condition]=json.loads(p.read_text()) if p.exists() else None
    records.append(record)
out=root/'reports/crossscale_followup/result_summary.json'
out.write_text(json.dumps(records,indent=2))
print(json.dumps(records,indent=2))
