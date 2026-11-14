#!/usr/bin/env python3
"""Exact finite-state recurrence audit; no optimizer or generated-history gold labels."""
import gzip,hashlib,importlib.util,json,sys
from collections import Counter,defaultdict
from fractions import Fraction as Q
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.attack_state_audit import input_fingerprint,finite_state_fingerprint
from training.past_duration_timeline import duration_history,duration_batch,append_duration_generated,PastDurationTimelineModel

def main():
 torch.set_num_threads(1);spec=importlib.util.spec_from_file_location('state177parent',ROOT/'scripts/train-past-duration-v176.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);base,parent,rows,vocab,deltas,events,trace,timeline,batches=h.data();report176=json.loads((ROOT/'training/reports/past-duration-v176.json').read_text());folder=ROOT/'training/research-archives/cycle-state-v177';folder.mkdir(exist_ok=True);source_groups={};results=[];replays=0
 for arm in ('control','past_duration'):
  groups=defaultdict(list)
  for i in range(851):groups[input_fingerprint(parent.subset(batches[arm],[i]))].append(i)
  conflicts=[]
  for ids in groups.values():
   if len(ids)>1:conflicts.append(dict(indices=ids,pitch_targets=[rows[i]['target']['pitch'] for i in ids]))
  ceiling=sum(max(Counter(rows[i]['target']['pitch'] for i in ids).values()) for ids in groups.values())/851
  source_groups[arm]=dict(unique_inputs=len(groups),duplicate_groups=conflicts,conflicting_pitch_groups=sum(len(set(g['pitch_targets']))>1 for g in conflicts),deterministic_source_pitch_ceiling=ceiling)
  for seed in (17,29):
   expected=next(x for x in report176['results'] if x['arm']==arm and x['seed']==seed);fp=ROOT/f'training/research-archives/past-duration-v176/{arm}-{seed}-feedback.json.gz';assert parent.sha(fp)==expected['feedback_sha256'];raw=json.loads(gzip.decompress(fp.read_bytes()));checkpoint=fp.parent/f'{arm}-{seed}-768.pt';assert parent.sha(checkpoint)==expected['final_checkpoint_sha256'];model=PastDurationTimelineModel(len(vocab['durations']),len(vocab['waits']),len(deltas));model.load_state_dict(torch.load(checkpoint,weights_only=False)['model']);model.eval();cases=[]
   for case in raw:
    i=case['candidate_index'];at=trace[rows[i]['source_current_index']];key=lambda e:(Q(e['onset_quarters']),Q(e['grace_offset_quarters']));history=duration_history([e for e in events if key(e)<=key(at)]);seen_input={};seen_state={};input_pairs=[];state_pairs=[]
    for step,decision in enumerate(case['decisions']):
     b=duration_batch([history],arm=='past_duration');a=input_fingerprint(b);s=finite_state_fingerprint(history);classes=decision['raw_classes']
     if a in seen_input:
      previous,old_classes=seen_input[a];assert old_classes==classes;input_pairs.append(dict(previous=previous,current=step,period=step-previous))
     else:seen_input[a]=(step,classes)
     state=(a,s)
     if state in seen_state:
      previous,old_length=seen_state[state];state_pairs.append(dict(previous=previous,current=step,period=step-previous,earlier_full_history_length=old_length,current_full_history_length=len(history),same_last64_input_and_semantic_state=True))
     else:seen_state[state]=(step,len(history))
     if step%16==0 or (state_pairs and state_pairs[-1]['current']==step and len(state_pairs)==1):
      with torch.no_grad():actual=[int(head[0].argmax()) for head in model(b)]
      assert actual==classes;replays+=1
     candidate=decision.get('candidate')
     if candidate is None or candidate['onset_quarters'] is None:break
     history=append_duration_generated(history,candidate)
    cases.append(dict(candidate_index=i,stop=case['stop'],generated_attacks=len(case['events']),input_repeat_count=len(input_pairs),finite_state_repeat_count=len(state_pairs),first_input_repeat=input_pairs[0] if input_pairs else None,first_finite_state_repeat=state_pairs[0] if state_pairs else None))
   results.append(dict(arm=arm,seed=seed,checkpoint_sha256=parent.sha(checkpoint),feedback_sha256=parent.sha(fp),cases=cases,input_repeat_cases=sum(x['input_repeat_count']>0 for x in cases),finite_state_repeat_cases=sum(x['finite_state_repeat_count']>0 for x in cases)))
 report=dict(date='2026-11-14',parent_report_sha256=parent.sha(ROOT/'training/reports/past-duration-v176.json'),source_input_groups=source_groups,results=results,saved_weight_queries_replayed=replays,optimizer_updates=0,installed=False,promoted=False,scope='Same single TRAIN work and reused96step probes. Exact model-input recurrence is separated from full finite generation-state recurrence, including masked current duration. Absolute time removed only by translation, keeping rational relative onsets/meter/phase. No source successors assigned to generated histories. Missing repeats within96steps do not rule out later recurrence; no claim longer context alone will solve musicity.')
 parent.write(ROOT/'training/reports/cycle-state-v177.json',report);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
