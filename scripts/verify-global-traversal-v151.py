#!/usr/bin/env python3
"""Separate hand-read section endpoints, independent of the Global parser."""
import json,sys
from fractions import Fraction as F
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.pitched_event_groups import read_pitched_event_groups
# Quarter-note endpoints read directly from original skip expressions.
# body, first ending, second ending; following section starts after both written endings.
sections={1:[('0','177/4','193/4','209/4'),('209/4','385/4','401/4','104')],5:[('0','21','24','27'),('27','99')],6:[('0','63/2','36','81/2'),('81/2','144','297/2','153')],2:[('0','48'),('48','96')],3:[('0','96'),('96','240')],4:[('0','96'),('96','240')],7:[('0','80'),('80','272')],8:[('0','80'),('80','272')]}
def main():
 report=json.loads((ROOT/'training/reports/global-traversal-v151.json').read_text());parent=json.loads((ROOT/'training/reports/form-candidate-v148.json').read_text());count=0
 for r in report['movements']:
  i=r['movement'];segments=[]
  for section in sections[i]:
   x=list(map(F,section))
   if len(x)==2:segments.extend([(x[0],x[1])]*2)
   else:segments.extend([(x[0],x[1]),(x[1],x[2]),(x[0],x[1]),(x[2],x[3])])
  midi=read_pitched_event_groups(ROOT/parent['movements'][i-1]['midi_path']);tpq=midi['ticks_per_quarter'];clock=F(0);expected=[]
  for a,b in segments:
   for index,n in enumerate(midi['notes']):
    onset=F(n['onset_tick'],tpq)
    if a<=onset<b:expected.append(dict(source_note_index=index,pitch=n['pitch'],performed_onset=str(clock+onset-a),source_onset=str(onset)))
   clock+=b-a
  assert expected==r['projected_attack_map'];assert str(clock)==r['global_plan']['performed_length'];assert not r['boundary_crossings'];assert r['compiler_note_performance_verified'] is False and r['training_ready'] is False
  count+=len(expected)
 out=dict(manually_read_section_plans_verified=8,projected_attack_records_verified=count,boundary_crossings=0,actual_voice_compiler_traversal_verified=False,training_ready=False,optimizer_updates=0)
 (ROOT/'training/reports/global-traversal-v151-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
