#!/usr/bin/env python3
"""Describe every TRAIN all-zero tail and its genuine source successor; no labels changed."""
import hashlib,importlib.util,json,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.grace_notation import encode_written_events
def main():
 s=importlib.util.spec_from_file_location('train113',ROOT/'scripts/train-future-attacks-v113.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);_,_,rows,old,val,new,views,_,_,_,_,_,_=m.setup();out=[]
 for k in [2,4,8]:
  cases=[]
  for i in old+new:
   row=rows[i];pitches=[t['pitch'] for t in row['observed'] if t['pitch'] is not None]
   if len(pitches)>=k+1 and len(set(pitches[-k-1:]))==1:
    cases.append(dict(record_index=i,work=row['canonical_work'],line=row['source_line'],source_previous_event_index=row['source_previous_event_index'],source_target_event_index=row['source_target_event_index'],last_pitch=pitches[-1],next_interval=row['target']['pitch']-pitches[-1],target=row['target'],intervening_timing=row['target_intervening_timing'],observed=row['observed']))
  out.append(dict(zero_intervals=k,contexts=len(cases),next_repeat=sum(c['next_interval']==0 for c in cases),next_exit=sum(c['next_interval']!=0 for c in cases),per_work=dict(Counter(c['work'] for c in cases)),cases=cases if k==8 else None))
 terminal=json.loads((ROOT/'training/source-candidates/kopprasch-op6/notation-events-quarantined.json').read_text())['studies']['40'];tokens,_=encode_written_events(terminal['concert_events'],include_silence=True);last=max(i for i,t in enumerate(tokens) if t['pitch'] is not None);pitch=tokens[last]['pitch'];attacks=[t for t in tokens[:last+1] if t['pitch'] is not None];run=0
 for t in reversed(attacks):
  if t['pitch']!=pitch:break
  run+=1
 assert last==297 and all(t['pitch'] is None for t in tokens[last+1:]);assert any(e['kind']=='bar' and e['mark']=='|.' for e in terminal['concert_events']);assert not any(rows[i]['canonical_work']=='KoppraschG:Op6:40' and rows[i]['source_previous_event_index']==last for i in old+new);termination=dict(work='KoppraschG:Op6:40',last_attack_event_index=last,terminal_same_pitch_attacks=run,pitch=pitch,trailing_silence=tokens[last+1:],explicit_final_barline=True,training_row_after_last_attack=False,terminal_targets_in_current_four_heads=False,interpretation='Whole verified study ends in silence and finalbar. Current next-attack rows omit positions with no future attack, and the four-head decoder has no learned END class. This is a documented supervision gap, not proof of sole causation or authorization to fabricate endings on excerpts.')
 prior=json.loads((ROOT/'training/reports/context-divergence-v114-audit.json').read_text());assert all(x['contexts']==prior['training_contexts']['zero_interval_tail_counts'][str(x['zero_intervals'])] for x in out)
 result=dict(selection='Every unique TRAIN row with last2/4/8observed attack intervals exactly0; attacks across written silence remain linked. No musical-quality or data-cleaning labels.',results=out,terminal_source_evidence=termination,optimizer_updates=0,installed=False,changes_to_targets=0,limitations='Counts are overlapping source positions, not independent compositions or causation. Real repeated notes are valid. Never convert exits into hard runtime caps.');(ROOT/'training/reports/repeat-evidence-v114-audit.json').write_text(json.dumps(result,indent=2)+'\n');print([{k:v for k,v in x.items() if k not in ['cases','per_work']} for x in out]);print(out[-1]['per_work'])
if __name__=='__main__':main()
