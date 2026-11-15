#!/usr/bin/env python3
"""Raw source-prefix rollouts on the added work; all outputs and failures retained."""
import gzip,importlib.util,json,sys
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.visible_current_note import visible_history
from training.observed_attack_progress import ObservedProgressModel
from training.causal_tie_attacks import causal_tie_attacks
from training.attack_onset_delta import decode_onset_candidate
from training.past_duration_timeline import append_duration_generated

def main():
 torch.set_num_threads(1);spec=importlib.util.spec_from_file_location('trial185',ROOT/'scripts/train-observed-progress-v191.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 _,lines,vocab,deltas,_,_=m.data();folder=ROOT/'training/research-archives/observed-progress-v191';results=[]
 for seed in (17,29):
  for arm in ('control','observed_count'):
   model=ObservedProgressModel(len(vocab['durations']),len(vocab['waits']),len(deltas),arm=='observed_count');model.load_state_dict(torch.load(folder/f'{arm}-{seed}-2304.pt',weights_only=False)['model']);model.eval();raw=[]
   with torch.no_grad():
    for line in lines[1:]:
     trace=causal_tie_attacks(line['raw_events'])['trace'];key=lambda e:(Q(e['onset_quarters']),Q(e['grace_offset_quarters']))
     for index in (0,len(line['rows'])//2):
      at=trace[line['rows'][index]['source_current_index']];history=visible_history([e for e in line['raw_events'] if key(e)<=key(at)]);cache,z=model.cache_init(history);generated=[];decisions=[];stop='horizon_completed'
      for _ in range(160):
       classes=[int(head[0].argmax()) for head in z];e=cache['event'];decision=dict(raw_classes=classes);decisions.append(decision)
       try:candidate=decode_onset_candidate(classes,dict(pitch=e['pitch'],is_grace=e['role']=='grace_attack',pending_tie=True,onset_quarters=e['onset_quarters']),vocab['durations'],vocab['waits'],deltas)
       except ValueError as error:decision['error']=str(error);stop='invalid_raw_output';break
       decision['candidate']=candidate
       if candidate['onset_quarters'] is None:stop='unsupported_grace_timing';break
       if generated:
        gap=Q(candidate['onset_quarters'])-Q(generated[-1]['onset_quarters'])-Q(generated[-1]['notated_duration_quarters']);decision['overlap']=gap<0;decision['silence_head_disagrees']=gap!=Q(vocab['waits'][classes[3]])
       event=append_duration_generated([cache['event']],candidate)[-1];event.update(visible_local_duration_quarters=candidate['notated_duration_quarters'],visible_outgoing_tie=False);cache,z=model.cache_advance(cache,event);generated.append(candidate)
      raw.append(dict(line=line['line'],candidate_index=index,events=generated,decisions=decisions,stop=stop))
   counts=Counter()
   for r in raw:
    p=[e['pitch'] for e in r['events']];counts['generated_attacks']+=len(p);counts['complete160']+=len(p)==160
    counts['same24']+=any(len(set(p[j:j+24]))==1 for j in range(len(p)-23))
    counts['cycle8']+=any(len(set(p[j:j+8]))==2 and all(p[k]==p[k-2] for k in range(j+2,j+8)) for j in range(len(p)-7))
    counts['overlaps']+=sum(d.get('overlap',False) for d in r['decisions']);counts['silence_conflicts']+=sum(d.get('silence_head_disagrees',False) for d in r['decisions'])
   path=folder/f'{arm}-{seed}-other-feedback.json.gz';path.write_bytes(gzip.compress(json.dumps(raw,separators=(',',':')).encode(),mtime=0))
   result=dict(seed=seed,arm=arm,probes=len(raw),stops=dict(Counter(r['stop'] for r in raw)),**counts,raw_sha256=m.helper().helper().helper().sha(path));results.append(result);print(result,flush=True)
 m.helper().helper().helper().write(ROOT/'training/reports/observed-progress-v191-other-rollouts.json',dict(results=results,scope='Twelve prefixes of three historically reused works per model (four Bach movements one work). All four works TRAIN for both arms; exact matched normal source sampling; current observed-progress cue versus zero. Reused source probes, not heldout musicality or cross-style certification. No output modification.'))
if __name__=='__main__':main()
