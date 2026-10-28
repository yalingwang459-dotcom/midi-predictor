#!/usr/bin/env python3
"""Controlled articulation audit: preserve note-onsets/pitches,change note-offs only."""
import hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from training.trajectory_diagnostics import trajectory_pattern_summary

def labels(events):
 return [[127 if i==0 else n[2]-events[i-1][2]+127,0 if i==0 else n[0]-events[i-1][0]-events[i-1][3],n[3],0] for i,n in enumerate(events)]

def articulate(events,gap_ticks):
 out=[list(n) for n in events]
 for i in range(len(out)-1):
  interval=out[i+1][0]-out[i][0]
  if interval<=gap_ticks:raise ValueError('Cannot preserve positive durations')
  out[i][3]=interval-gap_ticks
 return out

def audit(events):
 cases=[]
 for gap in (0,1,2,3):
  changed=articulate(events,gap)
  assert [(n[0],n[2]) for n in changed]==[(n[0],n[2]) for n in events]
  cases.append(dict(gap_ticks=gap,patterns=trajectory_pattern_summary(labels(changed))))
 signature=cases[0]['patterns']['attack_order']
 if any(c['patterns']['attack_order']!=signature for c in cases):raise ValueError('Pitch repetition must not disappear from note-off changes')
 return cases

def main():
 root=Path(__file__).resolve().parent.parent;source=root/'training/runs/listening-validation-v40/private-manifest.json';manifest=json.loads(source.read_text());candidate=next(a for c in manifest['cases'] if c['id']=='case-2' for a in c['candidates'] if a['letter']=='C');real=audit(candidate['events'][8:]);controls=[]
 for family,pitches in [('same',[62]*24),('minor_second_alternation',[62,63]*12),('major_second_alternation',[62,64]*12)]:
  events=[[i*6,0,p,4,80] for i,p in enumerate(pitches)]
  controls.append(dict(family=family,articulations=audit(events)))
 report=dict(listener_case2C=real,controlled_patterns=controls,scope='Twelve synthetic plus4listener-case articulation variants. Same onsets,pitch order,velocities,IOIs; only note-offs change. Establishes structural pitch-order invariance,not that legato/staccato have identical expressive quality or that every repetition is bad. No objective fitting,training,new predictions or app change.')
 out=root/'training/reports/articulation-invariance-v42.json';out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(real_case=[dict(gap=c['gap_ticks'],touching=c['patterns']['touching'],attack_order=c['patterns']['attack_order']) for c in real],controls=len(controls),status='Pitch-order invariance passed;musical-quality objective not validated'),indent=2))
if __name__=='__main__':main()
