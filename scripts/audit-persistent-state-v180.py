#!/usr/bin/env python3
"""Reconstruct actual persistent caches; distinguish behavior from exact state loops."""
import gzip,hashlib,importlib.util,json,sys
from fractions import Fraction as Q
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.persistent_attack_memory import PersistentAttackModel,completed_features
from training.past_duration_timeline import duration_history,append_duration_generated
from training.attack_onset_delta import decode_onset_candidate

def key(cache):
 h=hashlib.sha256()
 for k in ('before','current'):
  t=cache[k].detach().cpu().contiguous();h.update(k.encode());h.update(t.numpy().tobytes())
 e=cache['event'];m=e['meter'];meta=[e['pitch'],e['role'],m,str(Q(e['bar_position_quarters'])%Q(m[0]*4,m[1])),e['known_duration_quarters']];h.update(json.dumps(meta,separators=(',',':')).encode());return h.hexdigest()
def main():
 torch.set_num_threads(1);spec=importlib.util.spec_from_file_location('audit180',ROOT/'scripts/train-persistent-memory-v180.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);old,parent,rows,vocab,deltas,events,trace,full,b,seq=h.data();report=json.loads((ROOT/'training/reports/persistent-memory-v180.json').read_text());results=[];calls=0;maximum=0;native_checks=0
 for seed in (17,29):
  run=next(r for r in report['results'] if r['arm']=='persistent' and r['seed']==seed);folder=ROOT/'training/research-archives/persistent-memory-v180';p=folder/f'persistent-{seed}-1280.pt';assert parent.sha(p)==run['final_checkpoint_sha256'];rawp=folder/f'persistent-{seed}-feedback.json.gz';assert parent.sha(rawp)==run['feedback_sha256'];raw=json.loads(gzip.decompress(rawp.read_bytes()));model=PersistentAttackModel(len(vocab['durations']),len(vocab['waits']),len(deltas));model.load_state_dict(torch.load(p,weights_only=False)['model']);model.eval()
  for case in raw:
   i=case['candidate_index'];at=trace[rows[i]['source_current_index']];moment=lambda e:(Q(e['onset_quarters']),Q(e['grace_offset_quarters']));history=duration_history([e for e in events if moment(e)<=moment(at)]);seen={};pair=None
   with torch.no_grad():
    cache,z=model.cache_init(history)
    for step,decision in enumerate(case['decisions']):
     assert cache['before'].grad_fn is None and cache['current'].grad_fn is None;maximum=max(maximum,cache['before'].numel()+cache['current'].numel());fingerprint=key(cache)
     if step%40==0:
      native=model.queries(completed_features(history),[len(history)-1]);assert all(torch.allclose(a,b,atol=2e-6,rtol=2e-6) for a,b in zip(z,native));native_checks+=1
     actual=[int(head[0].argmax()) for head in z];assert actual==decision['raw_classes'];calls+=1
     if fingerprint in seen:
      previous,classes=seen[fingerprint];assert classes==actual
      if pair is None:pair=dict(previous=previous,current=step,period=step-previous)
     else:seen[fingerprint]=(step,actual)
     candidate=decision.get('candidate')
     if candidate is None or candidate['onset_quarters'] is None:break
     event=append_duration_generated([cache['event']],candidate)[-1];history.append(event);cache,z=model.cache_advance(cache,event)
   results.append(dict(seed=seed,candidate_index=i,stop=case['stop'],generated_attacks=len(case['events']),first_exact_cache_state_repeat=pair))
 out=dict(results=results,raw_decisions_replayed=calls,generated_full_prefix_recompute_checks=native_checks,exact_cache_repeat_cases=sum(r['first_exact_cache_state_repeat'] is not None for r in results),max_cached_tensor_elements=maximum,cache_shapes=dict(before=[1,1,48],current=[33]),no_autograd_history_retained=True,optimizer_updates=0,limits='Cache tensors only, not total process/model memory. No exact repeat within160does not mean absence of effective forgetting or behavioral loops; cache state can still converge despite no explicit window reset.')
 parent.write(ROOT/'training/reports/persistent-memory-v180-state-audit.json',out);print(json.dumps(out,indent=2))
if __name__=='__main__':main()
