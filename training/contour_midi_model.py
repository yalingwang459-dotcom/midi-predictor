"""Causal contour features, learned through ordinary next-note supervision."""
import copy,math
import torch
from torch import nn
from .relative_midi_model import RelativeMidiModel

def contour_features(sequence):
 p=sequence['pitch'].float();known=sequence['timing'][:,1].bool();starts=(~known).nonzero().flatten().tolist()
 if not len(p) or not starts or starts[0]!=0:raise ValueError('History must start with an unknown incoming interval')
 rows=[]
 for start,end in zip(starts,starts[1:]+[len(p)]):
  q=p[start:end];n=torch.arange(1,len(q)+1,dtype=q.dtype,device=q.device);delta=torch.cat((q.new_zeros(1),q[1:]-q[:-1]));den=(n-1).clamp_min(1)
  rows.append(torch.stack(((q-q[0])/12,(q-q.cummin(0).values)/12,(q.cummax(0).values-q)/12,(q-q.cumsum(0)/n)/12,delta.gt(0).float().cumsum(0)/den,delta.lt(0).float().cumsum(0)/den,delta.eq(0).float().cumsum(0).sub(1)/den,n.log1p()/math.log(33)),dim=1))
 return torch.cat(rows)

class ContourMidiModel(RelativeMidiModel):
 def __init__(self,durations,waits,deltas,contour):
  super().__init__(durations,waits,deltas,True);self.rnn=nn.GRU(44,48,batch_first=True);self.contour=contour
 def embed(self,sequence):
  x=super().embed(sequence);features=contour_features(sequence) if self.contour else x.new_zeros(len(x),8)
  return torch.cat((x,features),dim=-1)
 def cache_init(self,history):
  cache,z=super().cache_init(history);cache['history']=copy.deepcopy(history);return cache,z
 def cache_advance(self,cache,event,observed_previous_duration='UNCHANGED'):
  # Research-only full rebuild preserves the entire observed contour exactly.
  h=copy.deepcopy(cache['history'])
  if observed_previous_duration!='UNCHANGED':h[-1]['known_duration_quarters']=observed_previous_duration
  h.append(copy.deepcopy(event));return self.cache_init(h)

def expand_contour_parent(state):
 result={k:v.clone() for k,v in state.items()};result['rnn.weight_ih_l0']=torch.nn.functional.pad(result['rnn.weight_ih_l0'],(0,8));return result
