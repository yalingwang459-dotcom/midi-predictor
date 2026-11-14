#!/usr/bin/env python3
"""Source-prefix/cache equivalence and explicit future-gradient rejection."""
import importlib.util,json,sys
from fractions import Fraction as Q
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.persistent_attack_memory import PersistentAttackModel,completed_features
from training.past_duration_timeline import duration_history

def main():
 torch.set_num_threads(1);spec=importlib.util.spec_from_file_location('proof179',ROOT/'scripts/train-persistent-memory-v180.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);old,parent,rows,vocab,deltas,events,trace,full,b,seq=h.data();quick='--quick' in sys.argv;ids=[0,1,8,32,64,127,128,255,256,400,600,800,850] if quick else list(range(851));key=lambda e:(Q(e['onset_quarters']),Q(e['grace_offset_quarters']));results=[]
 for seed in (17,29):
  model=PersistentAttackModel(len(vocab['durations']),len(vocab['waits']),len(deltas));model.load_state_dict(torch.load(ROOT/f'training/research-archives/long-window-v178/window128-{seed}-1024.pt',weights_only=False)['model']);model.eval();count=0;cache=None
  with torch.no_grad():
   expected=model.queries(seq,ids)
   for at,i in enumerate(ids):
    e=trace[rows[i]['source_current_index']];history=duration_history([e2 for e2 in events if key(e2)<=key(e)]);current=completed_features(history);native=model.queries(current,[len(history)-1])
    if quick or cache is None:cache,cached=model.cache_init(history)
    else:cache,cached=model.cache_advance(cache,history[-1],observed_previous_duration=history[-2]['known_duration_quarters'])
    for a,c,d in zip(expected,native,cached):assert torch.allclose(a[at],c[0],atol=2e-6,rtol=2e-6) and torch.allclose(a[at],d[0],atol=2e-6,rtol=2e-6)
    count+=1
  altered={k:v.clone() for k,v in seq.items()};i=400;altered['pitch'][i+1:]=60;altered['timing'][i:,-2:]=9
  with torch.no_grad():
   for a,c in zip(model.queries(seq,[i]),model.queries(altered,[i])):assert torch.equal(a,c)
  probe={k:v.clone() for k,v in seq.items()};probe['timing'].requires_grad_();z=model.queries(probe,[i]);sum(head.sum() for head in z).backward();g=probe['timing'].grad;assert torch.count_nonzero(g[i+1:])==0 and torch.count_nonzero(g[i,-2:])==0 and torch.count_nonzero(g[:i])>0
  results.append(dict(seed=seed,visible_prefix_cache_queries_checked=count,future_and_current_duration_mutation_invariant=True,future_and_current_duration_gradients_zero=True,past_gradients_nonzero=True))
 out=dict(results=results,quick_preflight=quick,optimizer_updates=0,scope='True-source input and recurrence implementation proof only, not trained music quality or generated-history gold supervision');parent.write(ROOT/('training/reports/persistent-memory-v179-quick.json' if quick else 'training/reports/persistent-memory-v179-verification.json'),out);print(json.dumps(out,indent=2))
if __name__=='__main__':main()
