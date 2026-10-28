#!/usr/bin/env python3
"""Validate pitch-review labels and separate fit/gate cohorts without fitting."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from training.listening_review import preference_pairs,store_feedback_cohorts

def main(path):
 root=Path(__file__).resolve().parent.parent;key=json.loads((root/'training/reports/pitch-preference-v43-key.json').read_text());payload=json.loads(path.read_text());all_labels=preference_pairs(payload,[c['id'] for c in key['cases']],schema='midi-listening-v43',letters='AB');by_id={c['id']:c for c in payload['cases']};out=root/'training/runs/pitch-preference-v43';summary={};parts={}
 for phase in ('fit','gate'):
  cohort=[c for c in key['cases'] if c['phase']==phase];ids=[c['id'] for c in cohort];part=dict(schema='midi-listening-v43',cases=[by_id[i] for i in ids]);parsed=preference_pairs(part,ids,schema='midi-listening-v43',letters='AB');count=len({p['case'] for p in parsed['pairs']})
  parts[phase]=part;summary[phase]=dict(contexts=len(ids),contexts_with_explicit_preference=count,pairs=len(parsed['pairs']))
 eligible=all(summary[p]['contexts_with_explicit_preference']>=2 for p in ('fit','gate'))
 locked=store_feedback_cohorts(out,parts,eligible)
 result=dict(cohorts=summary,eligible_for_predeclared_small_test=eligible,labels_locked=locked,scope='Collection only,no training. Allnatural/allunnatural/unsure yield no forced pairs. Gate labels separated and must not guide fitting/hyperparameters/epoch choice. These six contexts are not a general musicality benchmark.')
 (out/'collection-summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--ratings',type=Path,required=True);main(p.parse_args().ratings)
