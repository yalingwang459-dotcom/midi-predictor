"""Authentic suffix contexts with unchanged true next-note labels."""
import torch
KEYS=('pitch','interval','numeric','lengths')

def full_indices(records):
 lookup={(r['metadata']['domain'],r['metadata']['source_row']):i for i,r in enumerate(records) if r['metadata']['requested_length']==16}
 return [lookup[r['metadata']['domain'],r['metadata']['source_row']] for r in records]

def crop(tensors,ids,requested):
 length=torch.minimum(tensors['lengths'][ids],torch.as_tensor(requested,dtype=torch.long));assert bool((length>0).all());position=torch.arange(16)[None];offset=tensors['lengths'][ids]-length;indices=(offset[:,None]+position).clamp(max=15);pitch=tensors['pitch'][ids].gather(1,indices);numeric=tensors['numeric'][ids].gather(1,indices[:,:,None].expand(-1,-1,3));valid=position<length[:,None];pitch=pitch.masked_fill(~valid,0);numeric=numeric.masked_fill(~valid[:,:,None],0);numeric[:,0,1]=0
 interval=torch.full_like(pitch,255);interval[:,1:]=pitch[:,1:]-pitch[:,:-1]+127;interval.masked_fill_(~valid,255)
 return dict(pitch=pitch,interval=interval,numeric=numeric,lengths=length)

def batches(records,tensors,full,main,seed):
 import random
 rng=random.Random(seed+350000);out=[]
 template=[1]*5+[2]*5+[3]*6+[4]*6+[5]*5+[6]*5+[7]*4+[8]*4+list(range(9,17));assert len(template)==48 and sum(template)==272
 for ids in main:
  assert len(ids)==72
  available=[int(tensors['lengths'][full[i]]) for i in ids];original=[int(tensors['lengths'][i]) for i in ids];lengths=template[:];rng.shuffle(lengths);lengths=[min(x,y) for x,y in zip(lengths,available[:48])];delta=sum(original[:48])-sum(lengths)
  while delta:
   possible=[j for j in range(48) if (lengths[j]<available[j] if delta>0 else lengths[j]>1)];assert possible;j=rng.choice(possible);lengths[j]+=1 if delta>0 else -1;delta+=-1 if delta>0 else 1
  lengths+=original[48:];assert sum(lengths)==sum(original) and lengths[48:]==original[48:];out.append(lengths)
 return out
