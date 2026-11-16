"""Training-only real future pitch/time supervision on current causal memory.
Replicates v113 multi-horizon pitch supervision on the current v191 causal
representation, adding onset-span supervision. No future information at inference.
"""
import math
from fractions import Fraction as Q
import torch
from torch import nn
from torch.nn import functional as F
from .observed_attack_progress import ObservedProgressModel
HORIZONS=(2,4,8)

class CausalPhraseModel(ObservedProgressModel):
 def __init__(self,durations,waits,deltas):
  super().__init__(durations,waits,deltas,False)
  self.future_pitch=nn.ModuleList([nn.Linear(48,255) for _ in HORIZONS])
  self.future_time=nn.Linear(48,len(HORIZONS))
 def query_hidden(self,sequence,indices,visible):
  ids=torch.as_tensor(indices,dtype=torch.long,device=sequence['pitch'].device)
  if ids.ndim!=1 or not len(ids) or (ids<0).any() or (ids>=len(sequence['pitch'])).any() or visible.shape!=(len(sequence['pitch']),2):raise ValueError('Invalid phrase query')
  x=self.embed(sequence);maximum=int(ids.max())
  if maximum:
   states,_=self.rnn(x[:maximum][None]);before=states[0,(ids-1).clamp_min(0)];before=torch.where((ids>0)[:,None],before,torch.zeros_like(before))
  else:before=x.new_zeros(len(ids),48)
  current=x[ids].clone();current[:,31:33]=0;current[:,33:35]=visible[ids]
  _,state=self.rnn(current[:,None],before[None]);return state[-1]
 def queries(self,sequence,indices,visible):
  state=self.query_hidden(sequence,indices,visible);return [head(state) for head in self.heads]
 def training_queries(self,sequence,indices,visible):
  state=self.query_hidden(sequence,indices,visible)
  return [head(state) for head in self.heads],[head(state) for head in self.future_pitch],self.future_time(state)
 def inference_state(self):return {k:v for k,v in self.state_dict().items() if not k.startswith(('future_pitch.','future_time.'))}

def future_targets(history,n):
 if len(history)!=n+1:raise ValueError('Complete adjacent genuine attack history required')
 pitch=torch.full((n,len(HORIZONS)),-100,dtype=torch.long);times=torch.zeros(n,len(HORIZONS));mask=torch.zeros(n,len(HORIZONS),dtype=torch.bool)
 for i in range(n):
  for k,horizon in enumerate(HORIZONS):
   j=i+horizon
   if j>=len(history):continue
   pitch[i,k]=history[j]['pitch']-history[i]['pitch']+127
   delta=Q(history[j]['onset_quarters'])-Q(history[i]['onset_quarters'])
   if history[i]['role']==history[j]['role']=='note_attack' and delta>0:times[i,k]=math.log1p(float(delta));mask[i,k]=True
 return dict(pitch=pitch,times=times,time_mask=mask)

def auxiliary_loss(pitches,times,target,ids):
 ids=torch.as_tensor(ids,dtype=torch.long);labels=target['pitch'][ids];mask=target['time_mask'][ids]
 loss=sum(F.cross_entropy(head[labels[:,k]!=-100],labels[labels[:,k]!=-100,k]) if (labels[:,k]!=-100).any() else head.sum()*0 for k,head in enumerate(pitches))/len(HORIZONS)
 timing=F.smooth_l1_loss(times[mask],target['times'][ids][mask]) if mask.any() else times.sum()*0
 return loss+.2*timing
