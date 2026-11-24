"""Matched two-state model; optional removal of direct meter input to pitch only.
Use split_query_histories for batching; the legacy one-encoder helper is not valid.
"""
import math
from fractions import Fraction as Q
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence,pack_padded_sequence
from .relative_midi_model import RelativeMidiModel
from .persistent_attack_memory import completed_features
from .visible_current_note import visible_vector

class PitchMeterSplitModel(RelativeMidiModel):
 def __init__(self,durations,waits,deltas,clock_blind):
  super().__init__(durations,waits,deltas,True);self.pitch_rnn=nn.GRU(36,48,batch_first=True);self.clock_blind=clock_blind
 def pitch_input(self,x):
  if not self.clock_blind:return x
  out=x.clone();out[...,26:31]=0.;return out
 def heads_from(self,timing,pitch):return [self.heads[0](pitch)]+[head(timing) for head in self.heads[1:]]
 def queries(self,sequence,indices,visible):
  ids=torch.as_tensor(indices,dtype=torch.long,device=sequence['pitch'].device)
  if ids.ndim!=1 or not len(ids) or (ids<0).any() or (ids>=len(sequence['pitch'])).any() or visible.shape!=(len(sequence['pitch']),2):raise ValueError('Invalid causal query')
  x=self.embed(sequence);px=self.pitch_input(x);maximum=int(ids.max());zero=x.new_zeros(len(ids),48)
  if maximum:
   ts,_=self.rnn(x[:maximum][None]);ps,_=self.pitch_rnn(px[:maximum][None]);tb=torch.where((ids>0)[:,None],ts[0,(ids-1).clamp_min(0)],zero);pb=torch.where((ids>0)[:,None],ps[0,(ids-1).clamp_min(0)],zero)
  else:tb=pb=zero
  current=x[ids].clone();current[:,31:33]=0.;current[:,33:35]=visible[ids];_,t=self.rnn(current[:,None],tb[None]);_,p=self.pitch_rnn(self.pitch_input(current)[:,None],pb[None]);return self.heads_from(t[-1],p[-1])
 def cache_init(self,history):
  x=self.embed(completed_features(history));zero=x.new_zeros(1,1,48);tb=self.rnn(x[:-1][None])[1] if len(x)>1 else zero;pb=self.pitch_rnn(self.pitch_input(x[:-1])[None])[1] if len(x)>1 else zero;cache=dict(before=tb,pitch_before=pb,current=x[-1].clone(),event=dict(history[-1]),count=len(history));return cache,self.cache_query(cache)
 def cache_query(self,cache):
  current=cache['current'].clone();current[31:33]=0.;current[33:35]=current.new_tensor(visible_vector(cache['event']));_,t=self.rnn(current[None,None],cache['before']);_,p=self.pitch_rnn(self.pitch_input(current)[None,None],cache['pitch_before']);return self.heads_from(t[-1],p[-1])
 def cache_advance(self,cache,event,observed_previous_duration='UNCHANGED'):
  previous=cache['current'].clone()
  if observed_previous_duration!='UNCHANGED':
   d=observed_previous_duration
   if d is not None and Q(d)<=0:raise ValueError('Positive previous duration required')
   previous[31:33]=previous.new_tensor([math.log1p(float(Q(d))),1.] if d is not None else [0.,0.])
  previous[33:35]=0.;_,tb=self.rnn(previous[None,None],cache['before']);_,pb=self.pitch_rnn(self.pitch_input(previous)[None,None],cache['pitch_before']);new=self.embed(completed_features([cache['event'],event]))[-1];result=dict(before=tb,pitch_before=pb,current=new,event=dict(event),count=cache['count']+1);return result,self.cache_query(result)

def split_parent(state):
 out={k:v.clone() for k,v in state.items()}
 for k,v in state.items():
  if k.startswith('rnn.'):out['pitch_rnn.'+k[4:]]=v.clone()
 out['pitch_rnn.weight_ih_l0'][:,26:31]=0.;return out

def split_query_histories(model,prepared):
 if not prepared:raise ValueError('Nonempty histories required')
 lengths=[len(p['sequence']['pitch']) for p in prepared];combined={key:torch.cat([p['sequence'][key] for p in prepared]) for key in ('pitch','role','timing')};x=model.embed(combined);rows=[]
 for part,p in zip(x.split(lengths),prepared):
  row=part.clone();row[-1,31:33]=0.;row[-1,33:35]=row.new_tensor(p['visible']);rows.append(row)
 packed=pack_padded_sequence(pad_sequence(rows,batch_first=True),lengths,batch_first=True,enforce_sorted=False);_,t=model.rnn(packed);pitch_rows=[model.pitch_input(x) for x in rows];packed_pitch=pack_padded_sequence(pad_sequence(pitch_rows,batch_first=True),lengths,batch_first=True,enforce_sorted=False);_,p=model.pitch_rnn(packed_pitch);return model.heads_from(t[-1],p[-1])
