#!/usr/bin/env python3
"""Source-derived traversal map with explicit unsplittable Voice boundaries."""
import hashlib,json,sys
from fractions import Fraction
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.global_repeat_plan import global_repeat_plan
from training.pitched_event_groups import read_pitched_event_groups

def main():
 base=ROOT/'training/source-candidates/form-candidate-v148/original';parent=json.loads((ROOT/'training/reports/form-candidate-v148.json').read_text());records=[]
 for i,roman in enumerate(['i','ii','iii','iv','v','vi','vii','viii'],1):
  path=base/f'{i}-violin.ly';p=global_repeat_plan(path.read_text(),roman+'ViolinGlobal');merged=[]
  for s in p['spans']:
   s={k:Fraction(v) for k,v in s.items()}
   if merged and merged[-1]['source_end']==s['source_start']:
    merged[-1]['source_end']=s['source_end'];merged[-1]['performed_end']=s['performed_end']
   else:merged.append(s.copy())
  midi=read_pitched_event_groups(ROOT/parent['movements'][i-1]['midi_path']);tpq=midi['ticks_per_quarter'];boundaries=sorted({s[k] for s in merged for k in ['source_start','source_end']});crossings=[]
  for index,n in enumerate(midi['notes']):
   a=Fraction(n['onset_tick'],tpq);b=a+Fraction(n['duration_tick'],tpq)
   for boundary in boundaries:
    if a<boundary<b:crossings.append(dict(note_index=index,pitch=n['pitch'],onset=str(a),end=str(b),boundary=str(boundary)))
  projected=[]
  for s in merged:
   for index,n in enumerate(midi['notes']):
    a=Fraction(n['onset_tick'],tpq)
    if s['source_start']<=a<s['source_end']:projected.append(dict(source_note_index=index,pitch=n['pitch'],performed_onset=str(s['performed_start']+a-s['source_start']),source_onset=str(a)))
  records.append(dict(movement=i,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),global_plan=p,continuous_traversals=[{k:str(v) for k,v in s.items()} for s in merged],native_played_attacks=len(midi['notes']),projected_attacks=len(projected),boundary_crossings=crossings,projected_attack_map=projected,compiler_note_performance_verified=False,training_ready=False))
 out=dict(date='2026-11-13',scope='Source-only restricted Global traversal and MIDI attack index projection. Projection is not a rendered performance or ready training sequence.',movements=records,models_queried=0,optimizer_updates=0,training_admitted=False,installed=False)
 (ROOT/'training/reports/global-traversal-v151.json').write_text(json.dumps(out,indent=2)+'\n')
 for r in records:print(r['movement'],r['global_plan']['source_length'],r['global_plan']['performed_length'],r['native_played_attacks'],r['projected_attacks'],'crossings',len(r['boundary_crossings']))
if __name__=='__main__':main()
