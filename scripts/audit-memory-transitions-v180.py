#!/usr/bin/env python3
"""Same-source repeat/silence precision and recall, no generated gold assignment."""
import importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.persistent_attack_memory import PersistentAttackModel
from training.long_attack_window import WindowAttackModel

def binary(pred,true,mask):
 p,t=pred[mask],true[mask];tp=int((p&t).sum());fp=int((p&~t).sum());fn=int((~p&t).sum());return dict(tp=tp,fp=fp,fn=fn,positive_positions=int(t.sum()),precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None)
def main():
 torch.set_num_threads(1);spec=importlib.util.spec_from_file_location('transition180',ROOT/'scripts/train-persistent-memory-v180.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);old,parent,rows,vocab,deltas,events,trace,full,b,seq=h.data();results=[]
 for seed in (17,29):
  for arm in ('window128','persistent'):
   model=PersistentAttackModel(len(vocab['durations']),len(vocab['waits']),len(deltas)) if arm=='persistent' else WindowAttackModel(len(vocab['durations']),len(vocab['waits']),len(deltas),128);model.load_state_dict(torch.load(ROOT/f'training/research-archives/persistent-memory-v180/{arm}-{seed}-1280.pt',weights_only=False)['model']);model.eval()
   with torch.no_grad():z=h.forward(model,arm,seq,b,list(range(851)));p=z[0].argmax(-1);w=z[3].argmax(-1)
   nonzero=torch.tensor([v!='0' for v in vocab['waits']]);results.append(dict(arm=arm,seed=seed,repeats=binary(p==127,b['labels'][:,0]==127,b['label_mask'][:,0]),silence_head=binary(nonzero[w],nonzero[b['labels'][:,3]],b['label_mask'][:,3])))
 out=dict(results=results,optimizer_updates=0,scope='Same TRAIN work/positions only, not heldout or musicity. Silence head assessed separately from onset-implied gaps.');parent.write(ROOT/'training/reports/persistent-memory-v180-transitions.json',out);print(json.dumps(out,indent=2))
if __name__=='__main__':main()
