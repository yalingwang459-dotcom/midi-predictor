#!/usr/bin/env python3
"""Report every predeclared paired seed, including rest-separated pitch loops."""
import json,sys
sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from training.trajectory_diagnostics import trajectory_pattern_summary
from pathlib import Path
root=Path(__file__).resolve().parent.parent
p=root/'training/reports/listener-pitch-v44-evaluation.json';r=json.loads(p.read_text());out=[]
for experiment in r['results']:
 for case in experiment['raw_v40']:
  events=case['result']['generated_events'];labels=[[n[2]-events[i-1][2]+127 if i else 127,max(0,n[0]-events[i-1][0]-events[i-1][3]) if i else 0,n[3],n[4]//8] for i,n in enumerate(events)]
  case['result']['pattern_summary']=trajectory_pattern_summary(labels)
for seed in (42,43,44):
 arms={x['arm']:x for x in r['results'] if x['seed']==seed};entry={'seed':seed}
 for arm,x in arms.items():
  entry[arm]=dict(fit_margin=x['fit_margin'],gate_margin=x['gate_margin'],gate_preferred_higher=sum(v>0 for v in x['gate_margin']),validation_pitch_nll=x['validation']['macro_style_pitch_nll'],validation_pitch_accuracy=x['validation']['macro_style_pitch_accuracy'],old_v40_patterns=[dict(case=a['case'],pitch_attack_order=a['result']['pitch_sequence_stats'],touching=a['result']['time_adjacent_stats'],pattern_summary=a['result']['pattern_summary']) for a in x['raw_v40']])
 entry['gate_margin_change_preference_minus_control']=[a-b for a,b in zip(arms['preference']['gate_margin'],arms['control']['gate_margin'])];out.append(entry)
summary=dict(reference=r['reference'],paired_results=out,optimizer_updates=600,scope='Only two fit contexts and two gate contrasts; no musicality/generalization certification, no desktop installation. Gate never used to tune/select. Pitch order across rests and touching attacks reported separately.')
(root/'training/reports/listener-pitch-v44-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
for x in out:
 print(json.dumps({k:v for k,v in x.items() if k not in ('control','preference')}))
 for arm in ('control','preference'):
  a=x[arm];print(arm,a['gate_preferred_higher'],a['validation_pitch_nll'],[(b['case'],b['pitch_attack_order']['longest_same_pitch_run']) for b in a['old_v40_patterns']])
