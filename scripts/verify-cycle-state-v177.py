#!/usr/bin/env python3
"""Independently extend every exact finite-state recurrence case, no optimizer."""
import gzip,hashlib,importlib.util,json,sys
from fractions import Fraction as Q
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.attack_state_audit import input_fingerprint,finite_state_fingerprint
from training.past_duration_timeline import duration_history,duration_batch,append_duration_generated,PastDurationTimelineModel
from training.attack_onset_delta import decode_onset_candidate

def main():
 torch.set_num_threads(1);spec=importlib.util.spec_from_file_location('verifycycle177',ROOT/'scripts/train-past-duration-v176.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);base,parent,rows,vocab,deltas,events,trace,timeline,batches=h.data();audit=json.loads((ROOT/'training/reports/cycle-state-v177.json').read_text());folder=ROOT/'training/research-archives/cycle-state-v177';protocol=dict(selection='ALLv177cases with exact model-input AND semantic finite-state recurrence within original96steps; no cherry-picked subset',extended_horizon=160,models_frozen=True,source_future_labels_used=False,optimizer_updates=0);pp=ROOT/'training/reports/cycle-state-v177-extension-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:parent.write(pp,protocol)
 results=[];payload=[];queries=0
 for run in audit['results']:
  arm,seed=run['arm'],run['seed'];path=ROOT/f'training/research-archives/past-duration-v176/{arm}-{seed}-768.pt';assert parent.sha(path)==run['checkpoint_sha256'];model=PastDurationTimelineModel(len(vocab['durations']),len(vocab['waits']),len(deltas));model.load_state_dict(torch.load(path,weights_only=False)['model']);model.eval();raw=json.loads(gzip.decompress(path.parent.joinpath(f'{arm}-{seed}-feedback.json.gz').read_bytes()))
  for case in run['cases']:
   pair=case['first_finite_state_repeat']
   if pair is None:continue
   index=case['candidate_index'];original=next(c for c in raw if c['candidate_index']==index);at=trace[rows[index]['source_current_index']];key=lambda e:(Q(e['onset_quarters']),Q(e['grace_offset_quarters']));history=duration_history([e for e in events if key(e)<=key(at)]);states=[];inputs=[];decisions=[];logits_at_pair=[]
   with torch.no_grad():
    for step in range(160):
     b=duration_batch([history],arm=='past_duration');states.append(finite_state_fingerprint(history));inputs.append(input_fingerprint(b));z=model(b);queries+=1;classes=[int(head[0].argmax()) for head in z]
     if step in (pair['previous'],pair['current']):logits_at_pair.append([head.clone() for head in z])
     if step<len(original['decisions']):assert classes==original['decisions'][step]['raw_classes']
     current=history[-1];state=dict(pitch=current['pitch'],is_grace=current['role']=='grace_attack',pending_tie=True,onset_quarters=current['onset_quarters']);candidate=decode_onset_candidate(classes,state,vocab['durations'],vocab['waits'],deltas);assert candidate['onset_quarters'] is not None;decisions.append(dict(raw_classes=classes,candidate=candidate));history=append_duration_generated(history,candidate)
   assert all(torch.equal(a,b) for a,b in zip(*logits_at_pair))
   starts=list(range(pair['previous'],160,pair['period']));assert all(states[j]==states[starts[0]] and inputs[j]==inputs[starts[0]] for j in starts)
   results.append(dict(arm=arm,seed=seed,candidate_index=index,original_first_cycle_pair=pair,extended_steps=160,exact_state_recurrence_steps=starts,exact_equal_logits_at_initial_pair=True));payload.append(dict(arm=arm,seed=seed,candidate_index=index,decisions=decisions))
 blob=gzip.compress(json.dumps(payload,separators=(',',':')).encode(),mtime=0);(folder/'extended-160.json.gz').write_bytes(blob);report=dict(results=results,selected_cases=len(results),independent_starting_positions=len({x['candidate_index'] for x in results}),actual_model_queries=queries,raw_extension_sha256=hashlib.sha256(blob).hexdigest(),original_prefix_decisions_replayed=sum(96 for _ in results),optimizer_updates=0,promoted=False,installed=False,limits='All exact-state cases extended under unchanged deterministic policy; no inference about other non-repeating or early-stop cases. Recurrence proof does not establish that longer context alone improves musicity. No source gold successors assigned to generated histories.')
 parent.write(ROOT/'training/reports/cycle-state-v177-verification.json',report);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
