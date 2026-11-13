#!/usr/bin/env python3
import hashlib,importlib.util,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 parent_path=ROOT/'training/reports/source-interior-v157-training.json';path=ROOT/'training/reports/pitch-class-v158-training.json';parent=json.loads(parent_path.read_text());report=json.loads(path.read_text());assert parent['complete'] and report['complete'];spec=importlib.util.spec_from_file_location('describe154',ROOT/'scripts/summarize-source-context-expansion-v154.py');helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper);pairs=[]
 for t in report['results']:
  c=next(a for a in parent['results'] if a['seed']==t['seed'] and a['arm']=='source_interiors');assert c['initial_state_sha256']==t['initial_state_sha256'];assert [a['schedule_sha256'] for a in c['checkpoints']]==[a['schedule_sha256'] for a in t['checkpoints']];pairs.append(dict(seed=t['seed'],wide256={k:c[k] for k in ['summary96','cold_summary96','old_validation','new_train_source']},octave12={k:t[k] for k in ['summary96','cold_summary96','old_validation','new_train_source']},descriptions={key:{'wide256':[helper.describe(x) for x in c[key]],'octave12':[helper.describe(x) for x in t[key]]} for key in ['cases96','cold_cases96']}))
 out=dict(control_sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest(),training_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),pairs=pairs,scope='Matched first-reference code period intervention, fixed data/source-interior loss/parameter trainability/initial tensors/schedules, no decoder alteration. Not a general musicality or architecture verdict.',installed=False,music_quality_verified=False)
 (ROOT/'training/reports/pitch-class-v158-paired.json').write_text(json.dumps(out,indent=2)+'\n')
 for arm in ['wide256','octave12']:
  print(arm)
  for key in ['summary96','cold_summary96']:print(key,{k:sum(p[arm][key][k] for p in pairs) for k in pairs[0][arm][key]})
  for cohort in ['cases96','cold_cases96']:
   cases=[c for p in pairs for c in p['descriptions'][cohort][arm]];print(cohort,'duration_variety',sum(c['unique_durations']>1 for c in cases),'positive_wait_cases',sum(c['positive_waits']>0 for c in cases))
if __name__=='__main__':main()
