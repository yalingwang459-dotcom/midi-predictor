#!/usr/bin/env python3
"""Sidecar pitch-order/timing audit of retained v39 outputs; no regeneration."""
import hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from training.trajectory_diagnostics import trajectory_pattern_summary

def summarize(raw):
 result=[]
 for p in raw:
  events=p['result']['generated_events']
  labels=[[127 if i==0 else n[2]-events[i-1][2]+127,0 if i==0 else n[0]-events[i-1][0]-events[i-1][3],n[3],0] for i,n in enumerate(events)]
  result.append(dict(work=p['work'],patterns=trajectory_pattern_summary(labels)))
 return result

def main():
 root=Path(__file__).resolve().parent.parent;source=root/'training/reports/capacity-note-personal-v39-evaluation.json';old=json.loads(source.read_text());groups={};records=[]
 def add(variant,seed,suite,raw):
  items=summarize(raw)
  for item in items:records.append(dict(variant=variant,seed=seed,suite=suite,**item))
 for seed,ref in old['reference'].items():
  add('v35reference',int(seed),'fixed_test',ref['raw']);add('v35reference',int(seed),'broad_validation',ref['broad_validation_raw'])
 for e in old['experiments']:
  for version in ('selected','last'):
   add(f"width{e['width']}_{version}",e['seed'],'fixed_test',e[version]['raw']);add(f"width{e['width']}_{version}",e['seed'],'broad_validation',e[version]['broad_validation_raw'])
 for suite in ('fixed_test','broad_validation'):
  groups[suite]={}
  for variant in sorted({r['variant'] for r in records}):
   rs=[r['patterns'] for r in records if r['suite']==suite and r['variant']==variant]
   groups[suite][variant]=dict(seed_work_cases=len(rs),touching_same_ge8=sum(r['touching']['same_pitch']>=8 for r in rs),attack_order_same_ge8=sum(r['attack_order']['same_pitch']>=8 for r in rs),additional_same_order_patterns=sum(r['touching']['same_pitch']<8<=r['attack_order']['same_pitch'] for r in rs),touching_alternating_ge8=sum(r['touching']['alternating_pitch']>=8 for r in rs),attack_order_alternating_ge8=sum(r['attack_order']['alternating_pitch']>=8 for r in rs),additional_alternating_order_patterns=sum(r['touching']['alternating_pitch']<8<=r['attack_order']['alternating_pitch'] for r in rs))
 report=dict(source_report_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),summary=groups,records=records,scope='Offline sidecar only; old touching metrics preserved. Attack-order statistics intentionally span rests,with gap magnitudes retained per case. Long rests can separate phrases; flags do not automatically imply poor music,causal failure,or human labels. >=8descriptive strata predate listener review,not a new output limit or training reward. No new predictions,weights,runtime or audio changes.')
 out=root/'training/reports/rest-separated-pattern-audit-v41.json';out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(groups,indent=2))
if __name__=='__main__':main()
