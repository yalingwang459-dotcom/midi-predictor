#!/usr/bin/env python3
"""Causal observed-count readiness, not a proof that missing counts cause loops."""
import importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.observed_attack_progress import ObservedProgressModel,expand_progress_parent
from training.visible_current_note import VisibleCurrentModel,visible_history,visible_vector
from training.persistent_attack_memory import completed_features
from training.causal_tie_attacks import causal_tie_attacks
def main():
 torch.set_num_threads(1);s=importlib.util.spec_from_file_location('parent189',ROOT/'scripts/train-aba-replay-v189.py');h=importlib.util.module_from_spec(s);s.loader.exec_module(h);_,lines,vocab,deltas,_,_=h.data();writer=h.helper().helper();mapping=[];results=[]
 for line in lines:
  contract=causal_tie_attacks(line['raw_events']);ids=contract['attack_indices'];assert len(ids)==len(line['rows'])+1
  assert [r['source_current_index'] for r in line['rows']]==ids[:-1]
  mapping.append(dict(line=line['line'],source_positions=len(ids)-1,current_count_from_available_attacks_only=True))
 for seed in (17,29):
  original=torch.load(ROOT/f'training/research-archives/four-work-v187/four_works-{seed}-2048.pt',weights_only=False);old=VisibleCurrentModel(len(vocab['durations']),len(vocab['waits']),len(deltas),True);old.load_state_dict(original['model']);checks=0;maxdiff=0.
  for enabled in (False,True):
   model=ObservedProgressModel(len(vocab['durations']),len(vocab['waits']),len(deltas),enabled);saved=expand_progress_parent(original,model);model.load_state_dict(saved['model'])
   assert torch.count_nonzero(model.rnn.weight_ih_l0[:,35])==0
   for i,(name,param) in enumerate(model.named_parameters()):
    for k in ('exp_avg','exp_avg_sq'):
     if param.shape==saved['optimizer']['state'][i][k].shape and name=='rnn.weight_ih_l0':assert torch.count_nonzero(saved['optimizer']['state'][i][k][:,35])==0
   with torch.no_grad():
    for line in lines:
     ids=sorted({0,1,8,len(line['rows'])//2,len(line['rows'])-1});a=old.queries(line['seq'],ids,line['metadata']);b=model.queries(line['seq'],ids,line['metadata'])
     for x,y in zip(a,b):
      assert torch.equal(x.argmax(-1),y.argmax(-1));torch.testing.assert_close(x.softmax(-1),y.softmax(-1),rtol=1e-4,atol=2e-5);maxdiff=max(maxdiff,float((x.softmax(-1)-y.softmax(-1)).abs().max()))
     checks+=len(ids)
   model.zero_grad();line=lines[0];z=model.queries(line['seq'],[1,8],line['metadata']);sum(x.sum() for x in z).backward();gradient=float(model.rnn.weight_ih_l0.grad[:,35].abs().sum());assert (gradient>0)==enabled
   results.append(dict(seed=seed,progress_enabled=enabled,zero_extension_parent_queries_checked=35,new_column_gradient=gradient,source_argmax_parent_identical=True))
  results[-1]['maximum_initial_probability_difference']=maxdiff
 writer.write(ROOT/'training/reports/observed-progress-v190.json',dict(complete=True,mapping=mapping,source_positions_checked=sum(x['source_positions'] for x in mapping),results=results,optimizer_updates=0,installed=False,scope='Query-only log1p(number of preceding observed attacks),no future length/END/phrase/repeat labels. Count is relative to supplied history start; tie continuations do not increment. Past new feature remains0,current future duration hidden. Existing recurrent memory may already represent progress; this establishes readiness only,not causal necessity, musicity or a cure.'))
 print(results)
if __name__=='__main__':main()
