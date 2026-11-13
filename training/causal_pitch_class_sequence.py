"""Observed first-reference pitch-class coordinates, with original register retained."""
import math
import torch
from .causal_source_sequence import CausalSourceSequenceModel

def first_reference_code(x,lengths,period):
 if type(period) is not int or period not in (12,256):raise ValueError('Unsupported code period')
 b,t,_=x.shape;index=torch.arange(t,device=x.device);valid=index[None,:]<lengths.to(x.device)[:,None];pitched=valid&(x[:,:,1]<2)&(x[:,:,1]>=0);first=pitched.long().argmax(-1);reference=torch.round(x[torch.arange(b,device=x.device),first,8]*127);pitch=torch.round(x[:,:,8]*127);angle=torch.remainder(pitch-reference[:,None],period)*(2*math.pi/period)
 return torch.stack([angle.sin(),angle.cos()],-1)*pitched[:,:,None]

class CausalPitchClassSequenceModel(CausalSourceSequenceModel):
 def __init__(self,durations,waits,period=12):
  if type(period) is not int or period not in (12,256):raise ValueError('Unsupported code period')
  super().__init__(durations,waits);self.pitch_period=period
 def sequence_logits(self,x,lengths):
  b,t,_=x.shape
  if not 1<=t<=64 or (lengths<1).any() or (lengths>t).any():raise ValueError('Invalid causal source window')
  index=torch.arange(t,device=x.device);valid=index[None,:]<lengths.to(x.device)[:,None];pitched=valid&(x[:,:,1]<2)&(x[:,:,1]>=0)
  if not pitched[torch.arange(b,device=x.device),lengths.to(x.device)-1].all():raise ValueError('Prefix must end at attack')
  code=first_reference_code(x,lengths,self.pitch_period)
  embedded=torch.cat([self.pitch(x[:,:,0].long()),self.role(x[:,:,1].long()),x[:,:,2:9]],-1);core,_=self.rnn(embedded)
  h=self.memory_in(embedded)+self.memory_positions[:t][None,:,:]+self.memory_code(code);allowed=(index[None,:]<=index[:,None])[None,:,:].expand(b,-1,-1)&valid[:,None,:];allowed=allowed.clone();allowed[:,:,0]|=~valid
  for block in self.memory_blocks:h=block(h,allowed)
  h=self.memory_norm(h)
  return [base(core)+head(h) for base,head in zip(self.heads,self.memory_heads)]
