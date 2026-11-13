#!/usr/bin/env python3
import hashlib,importlib.util,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 path=ROOT/'training/reports/cohort-context-v160-training.json';r=json.loads(path.read_text());assert r['complete'];spec=importlib.util.spec_from_file_location('describe160',ROOT/'scripts/summarize-source-context-expansion-v154.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);pairs=[]
 for seed in [17,29]:
  c=next(a for a in r['results'] if a['seed']==seed and a['arm']=='legacy');e=next(a for a in r['results'] if a['seed']==seed and a['arm']=='balanced');assert c['checkpoints'][0]['weight_sha256']==e['checkpoints'][0]['weight_sha256'];assert [p['control_schedule_sha256'] for p in c['checkpoints']]==[p['control_schedule_sha256'] for p in e['checkpoints']]
  for name in c['requested_by_cohort']:
   if name not in ['complete','added']:assert c['requested_by_cohort'][name]==e['requested_by_cohort'][name] and c['actual_by_cohort'][name]==e['actual_by_cohort'][name]
  metrics=['summary96','cold_summary96','old_validation','new_train_source','new_source_suffix8'];pairs.append(dict(seed=seed,legacy={k:c[k] for k in metrics},balanced={k:e[k] for k in metrics},exposures={arm:{k:a[k] for k in ['requested_by_cohort','actual_by_cohort']} for arm,a in [('legacy',c),('balanced',e)]},descriptions={key:{'legacy':[h.describe(x) for x in c[key]],'balanced':[h.describe(x) for x in e[key]]} for key in ['cases96','cold_cases96']},source_curves={'legacy':c['source_curves'],'balanced':e['source_curves']}))
 (ROOT/'training/reports/cohort-context-v160-paired.json').write_text(json.dumps(dict(training_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),pairs=pairs,scope='Matched source/context association test, same data IDs/final targets/global requests and restored optimizer. Interior targets are actual retained-source prefixes, not generated-history gold.',installed=False,music_quality_verified=False),indent=2)+'\n')
 for arm in ['legacy','balanced']:
  print(arm)
  for key in ['summary96','cold_summary96']:print(key,{k:sum(p[arm][key][k] for p in pairs) for k in pairs[0][arm][key]})
  for cohort in ['cases96','cold_cases96']:
   cases=[c for p in pairs for c in p['descriptions'][cohort][arm]];print(cohort,'duration_variety',sum(c['unique_durations']>1 for c in cases),'positive_wait_cases',sum(c['positive_waits']>0 for c in cases))
  print('source full accuracy',sum(p[arm]['new_train_source']['pitch_accuracy'] for p in pairs)/2,'source8 accuracy',sum(p[arm]['new_source_suffix8']['pitch_accuracy'] for p in pairs)/2)
if __name__=='__main__':main()
