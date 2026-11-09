#!/usr/bin/env python3
"""Can exact source targets reproduce the next training input through our rollout codec?"""
import hashlib,importlib.util,json,sys
from pathlib import Path
from fractions import Fraction
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.observed_meter import advance,vector

def main():
 spec=importlib.util.spec_from_file_location('v106',ROOT/'scripts/train-horn-expansion-v106.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);_,_,rows,old,val,new,views,timings,states,roster,durations,waits,source=m.setup();groups={i:'old_train' for i in old};groups.update({i:'validation' for i in val});groups.update({i:'new_train' for i in new});links={(r['canonical_work'],r['source_line'],r['source_previous_event_index']):i for i,r in enumerate(rows)};counts={k:Counter() for k in ['old_train','new_train','validation']};cases=[]
 for i,row in enumerate(rows):
  j=links.get((row['canonical_work'],row['source_line'],row['source_target_event_index']))
  if j is None:continue
  count=counts[groups[i]];count['transitions']+=1;intervening=row['target_intervening_timing'];literal=(row['observed']+intervening+[row['target']])[-64:];assert literal==rows[j]['observed'],'Source row links do not reconstruct next observed prefix'
  wait=sum((Fraction(t['written_duration_quarters']) for t in intervening),Fraction(0));meter=states[i]['meter'];phase=advance(meter,states[i]['phase_quarters'],row['observed'][-1]);generated=[]
  if wait:
   rest=dict(role='rest',pitch=None,written_duration_quarters=str(wait));generated.append(rest);phase=advance(meter,phase,rest)
  actual=(row['observed']+generated+[row['target']])[-64:];tokens_equal=actual==literal;meter_equal=meter==states[j]['meter'];phase_equal=meter_equal and phase==Fraction(states[j]['phase_quarters']);count['token_prefix_equal']+=tokens_equal;count['target_meter_equal']+=meter_equal;count['target_phase_equal']+=phase_equal
  if not tokens_equal:
   count['token_prefix_mismatch']+=1
   if any(t['role']!='rest' for t in intervening):count['silence_role_mismatch']+=1
   if len(intervening)>1:count['multiple_silence_events_merged']+=1
  if not phase_equal:count['phase_or_meter_mismatch']+=1
  if not meter_equal:count['unpredicted_meter_change']+=1
  if not tokens_equal or not phase_equal:cases.append(dict(group=groups[i],work=row['canonical_work'],line=row['source_line'],source_target_event_index=row['source_target_event_index'],input_tokens_equal=tokens_equal,source_intervening=intervening,generated_intervening=generated,source_next_state=states[j],generated_next_meter=meter,generated_next_phase=str(phase)))
 out=dict(scope='Frozen exact-source target replay through the current generation codec, no model updates or output corrections. Tests input consistency, not musicality or unique causal explanation of degeneration.',source_rows=len(rows),literal_source_replay_all_exact=True,groups={k:dict(v) for k,v in counts.items()},mismatches=cases,source_record_sha256=source['uncompressed_sha256'],optimizer_updates=0,installed=False);(ROOT/'training/reports/source-state-replay-v108.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out['groups'],indent=2))
if __name__=='__main__':main()
