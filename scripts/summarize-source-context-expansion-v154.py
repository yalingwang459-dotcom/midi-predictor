#!/usr/bin/env python3
import hashlib,json
from pathlib import Path
from collections import Counter
from fractions import Fraction as Q
ROOT=Path(__file__).resolve().parents[1]
def describe(c):
 events=c['events'];p=[e['pitch'] for e in events];delta=[b-a for a,b in zip(p,p[1:])]
 return dict(attacks=len(p),unique_durations=len({e['written_duration_quarters'] for e in events}),positive_waits=sum(Q(e['wait_quarters'])>0 for e in events),pitch_range=max(p)-min(p) if p else 0,interval_histogram=dict(Counter(delta)),duration_histogram=dict(Counter(e['written_duration_quarters'] for e in events)),wait_histogram=dict(Counter(e['wait_quarters'] for e in events)))
def main():
 path=ROOT/'training/reports/source-context-expansion-v154-training.json';r=json.loads(path.read_text());assert r['complete'];pairs=[]
 for seed in [17,29]:
  c=next(a for a in r['results'] if a['seed']==seed and a['arm']=='control');e=next(a for a in r['results'] if a['seed']==seed and a['arm']=='source_voice_expansion');assert c['initial_state_sha256']==e['initial_state_sha256'];pairs.append(dict(seed=seed,control={k:c[k] for k in ['summary96','cold_summary96','old_validation','new_train_source']},expansion={k:e[k] for k in ['summary96','cold_summary96','old_validation','new_train_source']},case_descriptions={key:{'control':[describe(x) for x in c[key]],'expansion':[describe(x) for x in e[key]]} for key in ['cases96','cold_cases96']}))
 out=dict(training_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),pairs=pairs,decision='NO_PROMOTION: source fit and structural diagnostics are not musicality approval',music_quality_verified=False,installed=False)
 (ROOT/'training/reports/source-context-expansion-v154-paired.json').write_text(json.dumps(out,indent=2)+'\n')
 for arm in ['control','expansion']:
  print(arm)
  for key in ['summary96','cold_summary96']:
   print(key,{name:sum(p[arm][key][name] for p in pairs) for name in pairs[0][arm][key]})
  for key in ['cases96','cold_cases96']:
   cases=[c for p in pairs for c in p['case_descriptions'][key][arm]];print(key,'varied_duration',sum(c['unique_durations']>1 for c in cases),'pause_cases',sum(c['positive_waits']>0 for c in cases))
if __name__=='__main__':main()
