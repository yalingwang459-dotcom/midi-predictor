"""Capacity-only causal MIDI model; warm growth keeps the old network output.
New recurrent units are active, but initially disconnected from old states and
outputs. No altered pitches, repeat limits or decoder rules.
"""
from fractions import Fraction as Q
import math
import torch
from torch import nn
from .observed_attack_progress import ObservedProgressModel
from .persistent_attack_memory import completed_features
from .visible_current_note import visible_vector

class CapacityStudioModel(ObservedProgressModel):
 def __init__(self,durations,waits,deltas,hidden):
  if type(hidden) is not int or hidden<48:raise ValueError('Capacity must be at least48')
  super().__init__(durations,waits,deltas,False);self.rnn=nn.GRU(36,hidden,batch_first=True);self.heads=nn.ModuleList(nn.Linear(hidden,n) for n in (255,2,durations,waits,deltas))
 def queries(self,sequence,indices,visible):
  ids=torch.as_tensor(indices,dtype=torch.long,device=sequence['pitch'].device)
  if ids.ndim!=1 or not len(ids) or (ids<0).any() or (ids>=len(sequence['pitch'])).any() or visible.shape!=(len(sequence['pitch']),2):raise ValueError('Invalid capacity query')
  x=self.embed(sequence);maximum=int(ids.max())
  if maximum:
   states,_=self.rnn(x[:maximum][None]);before=states[0,(ids-1).clamp_min(0)];before=torch.where((ids>0)[:,None],before,torch.zeros_like(before))
  else:before=x.new_zeros(len(ids),self.rnn.hidden_size)
  current=x[ids].clone();current[:,31:33]=0;current[:,33:35]=visible[ids]
  _,state=self.rnn(current[:,None],before[None]);return [h(state[-1]) for h in self.heads]
 def cache_init(self,history):
  x=self.embed(completed_features(history));before=self.rnn(x[:-1][None])[1] if len(history)>1 else x.new_zeros(1,1,self.rnn.hidden_size);cache=dict(before=before,current=x[-1].clone(),event=dict(history[-1]),count=len(history));return cache,self.cache_query(cache)
 def cache_query(self,cache):
  current=cache['current'].clone();current[31:33]=0;current[33:35]=current.new_tensor(visible_vector(cache['event']));_,state=self.rnn(current[None,None],cache['before']);return [h(state[-1]) for h in self.heads]
 def cache_advance(self,cache,event,observed_previous_duration='UNCHANGED'):
  previous=cache['current'].clone()
  if observed_previous_duration!='UNCHANGED':
   d=observed_previous_duration
   if d is not None and Q(d)<=0:raise ValueError('Invalid observed duration')
   previous[31:33]=previous.new_tensor([math.log1p(float(Q(d))),1.] if d is not None else [0.,0.])
  previous[33:35]=0;_,before=self.rnn(previous[None,None],cache['before']);new=self.embed(completed_features([cache['event'],event]))[-1];result=dict(before=before,current=new,event=dict(event),count=cache['count']+1);return result,self.cache_query(result)

def grow_state(old,model):
 """Copy each GRU gate separately; leave new units seeded, zero old<-new links."""
 state=model.state_dict();small=old['rnn.weight_hh_l0'].shape[1];large=model.rnn.hidden_size
 if small>large:raise ValueError('Cannot shrink capacity')
 for name,value in old.items():
  if value.shape==state[name].shape:state[name]=value.clone();continue
  if name.startswith('rnn.'):
   for gate in range(3):
    a=slice(gate*small,(gate+1)*small);b=slice(gate*large,gate*large+small)
    if name=='rnn.weight_hh_l0':state[name][b]=0;state[name][b,:small]=value[a]
    else:state[name][b]=value[a]
  elif name.startswith('heads.') and name.endswith('.weight'):state[name].zero_();state[name][:,:small]=value
  else:raise ValueError('Unexpected growth parameter '+name)
 return state
