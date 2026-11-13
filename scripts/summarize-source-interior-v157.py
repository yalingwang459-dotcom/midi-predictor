#!/usr/bin/env python3
import hashlib,importlib.util,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 path=ROOT/'training/reports/source-interior-v157-training.json';r=json.loads(path.read_text());assert r['complete'];spec=importlib.util.spec_from_file_location('describe157',ROOT/'scripts/summarize-source-context-expansion-v154.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);pairs=[]
 for seed in [17,29]:
  c=next(a for a in r['results'] if a['seed']==seed and a['arm']=='final_only');e=next(a for a in r['results'] if a['seed']==seed and a['arm']=='source_interiors');assert c['initial_state_sha256']==e['initial_state_sha256'];assert [x['schedule_sha256'] for x in c['checkpoints']]==[x['schedule_sha256'] for x in e['checkpoints']];assert c['checkpoints'][-1]['interior_queries_available']==e['checkpoints'][-1]['interior_queries_used'];pairs.append(dict(seed=seed,final_only={k:c[k] for k in ['summary96','cold_summary96','old_validation','new_train_source']},source_interiors={k:e[k] for k in ['summary96','cold_summary96','old_validation','new_train_source']},interior_queries_available=e['checkpoints'][-1]['interior_queries_available'],descriptions={key:{'final_only':[h.describe(x) for x in c[key]],'source_interiors':[h.describe(x) for x in e[key]]} for key in ['cases96','cold_cases96']}))
 out=dict(training_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),pairs=pairs,scope='New matched controls share first-observed reference/all-query implementation. Extra actual source-prefix labels are the objective change; no gold answers after self-history divergence. No claim of new phrase labels/musicality.',installed=False,music_quality_verified=False)
 (ROOT/'training/reports/source-interior-v157-paired.json').write_text(json.dumps(out,indent=2)+'\n')
 for arm in ['final_only','source_interiors']:
  print(arm)
  for key in ['summary96','cold_summary96']:print(key,{k:sum(p[arm][key][k] for p in pairs) for k in pairs[0][arm][key]})
  for cohort in ['cases96','cold_cases96']:
   cases=[c for p in pairs for c in p['descriptions'][cohort][arm]];print(cohort,'duration_variety',sum(c['unique_durations']>1 for c in cases),'positive_wait_cases',sum(c['positive_waits']>0 for c in cases))
if __name__=='__main__':main()
