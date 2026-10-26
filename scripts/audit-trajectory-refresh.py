#!/usr/bin/env python3
"""TRAIN-only stale-alternative audit; no retraining or test-driven negative mining."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.train import load_data
from training.temporal_note_model import dataset
from training.fresh_note_model import FreshNoteModel
from training.trajectory_contrast import build_pairs,trajectory_scores

def scores(model,states,labels):
 result=[]
 with torch.no_grad():
  for i in range(0,len(states),8):result.append(trajectory_scores(model,states[i:i+8],labels[i:i+8])[0])
 return torch.cat(result)

def main():
 torch.set_num_threads(1);_,rows,data_hash=load_data('training/data/source-integrity-personal-v29');selected=torch.tensor([j*256+i for j in range(3) for i in range(32)]);results=[]
 for seed in (42,43,44):
  root=Path(f'training/runs/trajectory-contrast-personal-v32/seed-{seed}');cache=torch.load(root/'pairs.pt',weights_only=True)
  if cache['data_hash']!=data_hash:raise ValueError('Cache data mismatch')
  ref=FreshNoteModel();ref.load_state_dict(torch.load(f'training/runs/source-repair-personal-v30/seed-{seed}/repaired.pt',weights_only=True)['model']);ref.requires_grad_(False);model=FreshNoteModel();model.load_state_dict(torch.load(root/'contrast-last.pt',weights_only=True)['model']);model.requires_grad_(False);indices=[cache['indices'][i] for i in selected.tolist()];x=dataset([rows['train'][i] for i in indices],64)[0];parts=[]
  for i in range(0,len(x),24):parts.append(build_pairs(model,x[i:i+24],24))
  fresh={k:torch.cat([p[k] for p in parts]) for k in parts[0]};positive=scores(model,fresh['positive_states'],fresh['positive_labels']);old_negative=scores(model,cache['negative_states'][selected],cache['negative_labels'][selected]);new_negative=scores(model,fresh['negative_states'],fresh['negative_labels']);ref_new=scores(ref,fresh['negative_states'],fresh['negative_labels']);old_margin=(positive-old_negative)-(cache['ref_positive'][selected]-cache['ref_negative'][selected]);fresh_margin=(positive-new_negative)-(cache['ref_positive'][selected]-ref_new)
  state_changed=(cache['negative_states'][selected]!=fresh['negative_states']).flatten(1).any(1);label_changed=(cache['negative_labels'][selected]!=fresh['negative_labels']).flatten(1).any(1)
  results.append(dict(seed=seed,pairs=len(x),train_row_indices=indices,mean_old_relative_margin=float(old_margin.mean()),mean_fresh_relative_margin=float(fresh_margin.mean()),old_proxy_win_fraction=float((old_margin>0).float().mean()),fresh_proxy_win_fraction=float((fresh_margin>0).float().mean()),changed_generated_trajectories=int((state_changed|label_changed).sum())))
 report=dict(data_hash=data_hash,results=results,scope='First32source-selected TRAIN pairs/style,96total,final contrast weights; frozen old alternatives versus fresh greedy alternatives from the same prefixes. Training diagnostic only,not heldout musical preference or a unique causal explanation. No new training or decoder changes.')
 Path('training/reports/trajectory-refresh-audit-v32.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps([{k:v for k,v in r.items() if k!='train_row_indices'} for r in results],indent=2))
if __name__=='__main__':main()
