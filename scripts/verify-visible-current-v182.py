#!/usr/bin/env python3
"""Visible current metadata proof: partial first head is not future tied total."""
import importlib.util,json,sys
from collections import Counter,defaultdict
from fractions import Fraction as Q
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.visible_current_note import VisibleCurrentModel,visible_history,visible_vector,expand_visible_parent
from training.persistent_attack_memory import completed_features

def main():
 torch.set_num_threads(1);spec=importlib.util.spec_from_file_location('proof182',ROOT/'scripts/train-visible-current-v183.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);old,parent,rows,vocab,deltas,events,trace,full,b,seq,metadata=h.data();quick='--quick' in sys.argv;ids=[0,1,5,8,32,64,128,256,400,600,800,849,850] if quick else list(range(851));key=lambda e:(Q(e['onset_quarters']),Q(e['grace_offset_quarters']));results=[]
 for seed in (17,29):
  model=VisibleCurrentModel(len(vocab['durations']),len(vocab['waits']),len(deltas),True);saved=torch.load(ROOT/f'training/research-archives/persistent-memory-v180/persistent-{seed}-1280.pt',weights_only=False);model.load_state_dict(expand_visible_parent(saved,model)['model'])
  with torch.no_grad():model.rnn.weight_ih_l0[:,-2:].fill_(.1)
  model.eval();cache=None
  with torch.no_grad():
   expected=model.queries(seq,ids,metadata)
   for at,i in enumerate(ids):
    e=trace[rows[i]['source_current_index']];history=visible_history([e2 for e2 in events if key(e2)<=key(e)]);v=torch.tensor([visible_vector(r) for r in history]);assert torch.equal(v[-1],metadata[i]);prefix=completed_features(history);native=model.queries(prefix,[len(history)-1],v)
    if quick or cache is None:cache,cached=model.cache_init(history)
    else:cache,cached=model.cache_advance(cache,history[-1],observed_previous_duration=history[-2]['known_duration_quarters'])
    for a,c,d in zip(expected,native,cached):assert torch.allclose(a[at],c[0],atol=2e-6,rtol=2e-6) and torch.allclose(a[at],d[0],atol=2e-6,rtol=2e-6)
  i=400;probe={k:v.clone() for k,v in seq.items()};probe['timing'].requires_grad_();v=metadata.clone().requires_grad_();z=model.queries(probe,[i],v);sum(a.sum() for a in z).backward();assert torch.count_nonzero(probe['timing'].grad[i,-2:])==0 and torch.count_nonzero(probe['timing'].grad[i+1:])==0 and torch.count_nonzero(v.grad[:i])==0 and torch.count_nonzero(v.grad[i+1:])==0 and torch.count_nonzero(v.grad[i])>0
  results.append(dict(seed=seed,source_prefixes_checked=len(ids),unobserved_current_total_or_future_metadata_not_leaked=True,visible_current_gradient_nonzero_under_nonzero_probe_weights=True))
 # Cohort labels are audit-only and remain original source successors.
 extensions=Counter();exits=Counter();groups=defaultdict(set)
 for i in range(2,851):
  if full[i]['pitch']==full[i-2]['pitch'] and full[i]['pitch']!=full[i-1]['pitch']:
   e=trace[rows[i]['source_current_index']];continuing=rows[i]['target']['pitch']==full[i-1]['pitch'];(extensions if continuing else exits)[e['duration_quarters']]+=1;groups[tuple(t['pitch'] for t in full[i-2:i+1])].add(continuing)
 out=dict(results=results,quick_preflight=quick,continuation_current_first_duration_counts=dict(extensions),exit_current_first_duration_counts=dict(exits),same_three_pitch_groups_with_both_successor_types=sum(len(v)==2 for v in groups.values()),optimizer_updates=0,scope='Current first written head and tie marker are visible score observations, not complete future tied duration. Probe column weights altered only inside verification object for nonvacuous tests; no saved model modified. Source cohort summaries are descriptive, not exit rules.')
 parent.write(ROOT/('training/reports/visible-current-v182-quick.json' if quick else 'training/reports/visible-current-v182-verification.json'),out);print(json.dumps(out,indent=2))
if __name__=='__main__':main()
