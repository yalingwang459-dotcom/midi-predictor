#!/usr/bin/env python3
import hashlib,importlib.util,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 path=ROOT/'training/reports/budget-continuation-v159-training.json';r=json.loads(path.read_text());assert r['complete'];p=json.loads((ROOT/'training/reports/budget-continuation-v159-protocol.json').read_text());spec=importlib.util.spec_from_file_location('describe159',ROOT/'scripts/summarize-source-context-expansion-v154.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);pairs=[]
 for t in r['results']:
  parent=next(a for a in p['parents'] if a['frame']==t['frame'] and a['seed']==t['seed']);old=json.loads((ROOT/parent['report_path']).read_text());c=next(a for a in old['results'] if a['seed']==t['seed'] and a['arm']=='source_interiors');pairs.append(dict(frame=t['frame'],seed=t['seed'],at256={k:c[k] for k in ['summary96','cold_summary96','old_validation','new_train_source']},at512={k:t[k] for k in ['summary96','cold_summary96','old_validation','new_train_source']},descriptions={key:{'at256':[h.describe(x) for x in c[key]],'at512':[h.describe(x) for x in t[key]]} for key in ['cases96','cold_cases96']},source_curves=t['source_curves']))
 (ROOT/'training/reports/budget-continuation-v159-paired.json').write_text(json.dumps(dict(training_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),pairs=pairs,scope='Fixed budget curve, every representation/seed retained, not best-model selection or musicality certification.',installed=False),indent=2)+'\n')
 for frame in ['wide256','octave12']:
  selected=[x for x in pairs if x['frame']==frame];print(frame)
  for milestone in ['at256','at512']:
   for key in ['summary96','cold_summary96']:print(milestone,key,{k:sum(p[milestone][key][k] for p in selected) for k in selected[0][milestone][key]})
   for cohort in ['cases96','cold_cases96']:
    cases=[c for a in selected for c in a['descriptions'][cohort][milestone]];print(milestone,cohort,'duration_variety',sum(c['unique_durations']>1 for c in cases),'pause_cases',sum(c['positive_waits']>0 for c in cases))
if __name__=='__main__':main()
