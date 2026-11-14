#!/usr/bin/env python3
"""Check that learned duration columns are active; same-TRAIN input ablation only."""
import importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.past_duration_timeline import PastDurationTimelineModel

def main():
 torch.set_num_threads(1);spec=importlib.util.spec_from_file_location('effect176',ROOT/'scripts/train-past-duration-v176.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);base,parent,rows,vocab,deltas,events,trace,timeline,batches=h.data();folder=ROOT/'training/research-archives/past-duration-v176';results=[]
 for seed in (17,29):
  for arm in ('control','past_duration'):
   model=PastDurationTimelineModel(len(vocab['durations']),len(vocab['waits']),len(deltas));saved=torch.load(folder/f'{arm}-{seed}-768.pt',weights_only=False);model.load_state_dict(saved['model']);model.eval();norm=float(model.rnn.weight_ih_l0[:,-2:].detach().norm())
   if arm=='control':assert norm==0;continue
   assert norm>0
   with torch.no_grad():
    enabled=model(batches['past_duration']);ablated=model(batches['control']);changed=[int((a.argmax(-1)!=b.argmax(-1)).sum()) for a,b in zip(enabled,ablated)]
   results.append(dict(seed=seed,new_column_weight_norm=norm,same_train_argmax_changes_when_ablated=changed,scope='Input ablation at fixed trained treatment weights; not a separate heldout or retraining advantage estimate'))
 parent.write(ROOT/'training/reports/past-duration-v176-effect.json',dict(results=results,control_new_columns_exact_zero=True,optimizer_updates=0))
 print(json.dumps(results,indent=2))
if __name__=='__main__':main()
