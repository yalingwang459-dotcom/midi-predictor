#!/usr/bin/env python3
"""All stored outputs plus full-history checks on actual generated count states."""
import gzip,importlib.util,json,sys
from fractions import Fraction as Q
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.observed_attack_progress import ObservedProgressModel
from training.visible_current_note import visible_history,visible_vector
from training.persistent_attack_memory import completed_features
from training.causal_tie_attacks import causal_tie_attacks
from training.past_duration_timeline import append_duration_generated
def main():
 torch.set_num_threads(1);s=importlib.util.spec_from_file_location('trial191',ROOT/'scripts/train-observed-progress-v191.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);_,lines,vocab,deltas,_,_=m.data();writer=m.helper().helper().helper();folder=ROOT/'training/research-archives/observed-progress-v191';results=[]
 with torch.no_grad():
  for seed in (17,29):
   for arm in ('control','observed_count'):
    model=ObservedProgressModel(len(vocab['durations']),len(vocab['waits']),len(deltas),arm=='observed_count');model.load_state_dict(torch.load(folder/f'{arm}-{seed}-2304.pt',weights_only=False)['model']);model.eval();decisions=checks=probes=0;maxdiff=0.
    for suffix in ('feedback','other-feedback'):
     raw=json.loads(gzip.decompress((folder/f'{arm}-{seed}-{suffix}.json.gz').read_bytes()))
     for probe in raw:
      line=next(x for x in lines if x['line']==probe.get('line','op50'));i=probe['candidate_index'];trace=causal_tie_attacks(line['raw_events'])['trace'];at=trace[line['rows'][i]['source_current_index']];key=lambda e:(Q(e['onset_quarters']),Q(e['grace_offset_quarters']));history=visible_history([e for e in line['raw_events'] if key(e)<=key(at)]);cache,z=model.cache_init(history)
      for step,record in enumerate(probe['decisions']):
       assert [int(h[0].argmax()) for h in z]==record['raw_classes'];assert cache['count']==len(history) and float(cache['current'][35])==0.;decisions+=1
       if step in (0,7,31,159):
        native=model.queries(completed_features(history),[len(history)-1],torch.tensor([visible_vector(e) for e in history]))
        for a,b in zip(native,z):
         assert torch.equal(a.argmax(-1),b.argmax(-1));maxdiff=max(maxdiff,float((a.softmax(-1)-b.softmax(-1)).abs().max()));torch.testing.assert_close(a.softmax(-1),b.softmax(-1),rtol=1e-4,atol=2e-5)
        checks+=1
       if step>=len(probe['events']):break
       candidate=probe['events'][step];event=append_duration_generated([cache['event']],candidate)[-1];event.update(visible_local_duration_quarters=candidate['notated_duration_quarters'],visible_outgoing_tie=False);history.append(event);cache,z=model.cache_advance(cache,event)
      probes+=1
    result=dict(seed=seed,arm=arm,raw_probes=probes,all_head_class_decisions_replayed=decisions,native_generated_history_queries_checked=checks,maximum_probability_difference=maxdiff,observed_count_matches_actual_history=True,past_column_always_zero=True);results.append(result);print(result,flush=True)
 writer.write(ROOT/'training/reports/observed-progress-cache-v191-verification.json',dict(results=results,optimizer_updates=0,scope='Native/cache checks on own generated histories, no source successor labels or output repair. Probability tolerance and exact argmax required; not bitexact floating point or musicity certification.'))
if __name__=='__main__':main()
