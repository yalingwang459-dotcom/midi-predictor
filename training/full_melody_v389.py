"""Genuine instrumental next-event labels and a fixed group-balanced schedule."""
from fractions import Fraction as Q
import torch
from training.history_window_v383 import arrays

def features(rows,vocab,window):
 duration={Q(v):i for i,v in enumerate(vocab['duration_quarters'])};wait={Q(v):i for i,v in enumerate(vocab['wait_quarters'])};fs=[];ys=[]
 for row in rows:
  fs.append(arrays(row['input'],window));t=row['target'];ys.append([t['pitch'],duration[Q(t['duration_quarters'])],wait[Q(t['wait_quarters'])],t['pitch']-row['input'][-1]['pitch']+127])
 return {k:torch.stack([x[k] for x in fs]) for k in fs[0]},torch.tensor(ys)

def draws(rows,seed,steps=400):
 groups=sorted({x['group'] for x in rows});assert len(groups)==5;g=torch.Generator().manual_seed(seed+389000);pools={group:[j for j,x in enumerate(rows) if x['group']==group] for group in groups};buffers={group:[] for group in groups};result=[]
 for _ in range(steps):
  batch=[]
  for group in groups:
   for _ in range(5):
    if not buffers[group]:buffers[group]=[pools[group][j] for j in torch.randperm(len(pools[group]),generator=g).tolist()]
    batch.append(buffers[group].pop())
  result.append(batch)
 return result

def objective(model,f,y):
 h=model.encode(**f);last=f['pitch'][torch.arange(len(y)),f['lengths']-1];pitch=model.pitch_logits(h,last);_,duration,wait,interval=model.heads(h,y[:,0],y[:,1]);ce=torch.nn.functional.cross_entropy;return ce(pitch,y[:,0])+.25*(ce(duration,y[:,1])+ce(wait,y[:,2])+ce(interval,y[:,3]))
