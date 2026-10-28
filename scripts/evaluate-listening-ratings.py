#!/usr/bin/env python3
"""Evaluate pre-existing score/human agreement; never fit to the listening set."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from training.listening_review import preference_pairs

def main(path):
 root=Path(__file__).resolve().parent.parent;key=json.loads((root/'training/reports/listening-validation-v40-key.json').read_text());payload=json.loads(path.read_text());labels=preference_pairs(payload,[c['id'] for c in key['cases']]);mapping={c['id']:{a['letter']:a for a in c['candidates']} for c in key['cases']};scores={}
 for metric in ('mean_pitch_log_probability','mean_joint_log_probability'):
  details=[]
  for pair in labels['pairs']:
   a=mapping[pair['case']][pair['preferred']]['scores'][metric];b=mapping[pair['case']][pair['rejected']]['scores'][metric]
   details.append(dict(**pair,margin=a-b,agreement=1 if a>b else 0 if a<b else .5))
  scores[metric]=dict(pairs=len(details),agreement=sum(d['agreement'] for d in details)/len(details) if details else None,details=details)
 result=dict(labels=labels,score_agreement=scores,scope='Five composition-disjoint TRAIN-sourced listening cases. Human judgments are diagnostic holdout for target selection,not training labels. Tiny correlated comparisons cannot establish musicality/generalization or validate a new objective; never tune and report on the same cases. No parameter update or deployment.')
 out=root/'training/runs/listening-validation-v40/human-evaluation.json';out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--ratings',type=Path,required=True);main(p.parse_args().ratings)
