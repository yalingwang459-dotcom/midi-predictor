"""Real targets with authentic histories of every available length, no output constraints."""
import torch
from training.direct_anchor_v374 import initial_views

def full_views(rows):
 return initial_views([dict(r,allowed_lengths=list(range(1,len(r['input'])+1))) for r in rows])
def matched_context_draws(sparse,full,control,seed):
 index={(v['source_position'],v['length']):j for j,v in enumerate(full)};available={}
 for v in full:available[v['source_position']]=max(available.get(v['source_position'],0),v['length'])
 g=torch.Generator().manual_seed(seed+380000);a=[];b=[]
 for batch in control:
  left=[];right=[]
  for j in batch:
   v=sparse[j];sid=v['source_position'];length=int(torch.randint(1,available[sid]+1,(1,),generator=g));left.append(index[sid,v['length']]);right.append(index[sid,length])
  a.append(left);b.append(right)
 return a,b
