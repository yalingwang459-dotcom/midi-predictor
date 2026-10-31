"""Research-only learned source-path retrieval, not unrestricted composition."""
import math
import torch
from torch import nn

def encode_events(notes,anchor,previous=None):
 out=[]
 for n in notes:
  gap=0 if previous is None else max(0,n[0]-previous[0]-previous[3]);interval=0 if previous is None else n[2]-previous[2]
  out.append([(n[2]-anchor)/24,interval/12,math.log2(n[3]+1)/7,math.log2(gap+1)/7,n[4]/127])
  previous=n
 return out

def padded(sequences):
 lengths=torch.tensor([len(s) for s in sequences]);x=torch.zeros(len(sequences),max(lengths),5)
 for i,s in enumerate(sequences):x[i,:len(s)]=torch.tensor(s)
 return x,lengths
class SourcePathModel(nn.Module):
 def __init__(self):
  super().__init__();self.context=nn.GRU(5,64,2,batch_first=True);self.future=nn.GRU(5,64,2,batch_first=True);self.cproj=nn.Linear(64,64);self.fproj=nn.Linear(64,64)
 def embed(self,sequences,side):
  x,lengths=padded(sequences);packed=nn.utils.rnn.pack_padded_sequence(x,lengths,batch_first=True,enforce_sorted=False);_,h=getattr(self,side)(packed);return nn.functional.normalize(getattr(self,'cproj' if side=='context' else 'fproj')(h[-1]),dim=-1)

def realize_path(context,source_context,source_future):
 """One uniform transposition; preserve all source intervals/durations/rests."""
 anchor=context[-1];source_anchor=source_context[-1];delta=anchor[2]-source_anchor[2];shift=anchor[0]+anchor[3]-source_anchor[0]-source_anchor[3]
 result=[(n[0]+shift,n[1],n[2]+delta,n[3],n[4]) for n in source_future]
 if any(not 0<=n[2]<=127 for n in result):return None
 return result
