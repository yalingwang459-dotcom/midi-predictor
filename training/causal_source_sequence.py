"""Source-prefix query supervision with a causal, first-observed pitch reference."""
from fractions import Fraction
import math
import torch
from torch import nn
from torch.nn import functional as F
from .relative_pitch_code import RelativePitchCodeModel

class CausalSourceSequenceModel(RelativePitchCodeModel):
 def __init__(self,durations,waits):super().__init__(durations,waits,'wide')
 def sequence_logits(self,x,lengths):
  b,t,_=x.shape
  if not 1<=t<=64 or (lengths<1).any() or (lengths>t).any():raise ValueError('Invalid causal source window')
  index=torch.arange(t,device=x.device);valid=index[None,:]<lengths.to(x.device)[:,None];pitched=valid&(x[:,:,1]<2)&(x[:,:,1]>=0)
  if not pitched[torch.arange(b,device=x.device),lengths.to(x.device)-1].all():raise ValueError('Prefix must end at attack')
  first=pitched.long().argmax(-1);reference=torch.round(x[torch.arange(b,device=x.device),first,8]*127);pitch=torch.round(x[:,:,8]*127);angle=torch.remainder(pitch-reference[:,None],256)*(2*math.pi/256);code=torch.stack([angle.sin(),angle.cos()],-1)*pitched[:,:,None]
  # Before the first attack, every code is zero. At a supervised attack the
  # reference is always at or before that attack, never the future last pitch.
  embedded=torch.cat([self.pitch(x[:,:,0].long()),self.role(x[:,:,1].long()),x[:,:,2:9]],-1);core,_=self.rnn(embedded)
  h=self.memory_in(embedded)+self.memory_positions[:t][None,:,:]+self.memory_code(code);allowed=(index[None,:]<=index[:,None])[None,:,:].expand(b,-1,-1)&valid[:,None,:];allowed=allowed.clone();allowed[:,:,0]|=~valid
  for block in self.memory_blocks:h=block(h,allowed)
  h=self.memory_norm(h)
  return [base(core)+head(h) for base,head in zip(self.heads,self.memory_heads)]
 def forward(self,x,lengths):
  z=self.sequence_logits(x,lengths);rows=torch.arange(x.shape[0],device=x.device);return [h[rows,lengths.to(x.device)-1] for h in z]

def source_interior_labels(token_lists,dv,wv):
 """Labels only the actual following source attack already inside each prefix.

 The last observed attack remains censored here; its external target is supplied
 separately by the original supervised row. No END or self-history source label.
 """
 out=torch.full((len(token_lists),max(map(len,token_lists)),4),-100,dtype=torch.long);supported=unsupported=0
 for row,tokens in enumerate(token_lists):
  following=None
  for i in range(len(tokens)-1,-1,-1):
   current=tokens[i]
   if current['pitch'] is None:continue
   if following is not None:
    nxt=tokens[following];wait=str(sum((Fraction(v['written_duration_quarters']) for v in tokens[i+1:following]),Fraction(0)));duration=nxt['written_duration_quarters']
    if dv.get(duration,0) and wv.get(wait,0):
     values=[nxt['pitch']-current['pitch']+127,int(nxt['role']=='grace'),dv[duration],wv[wait]];assert 0<=values[0]<255;out[row,i]=torch.tensor(values);supported+=1
    else:unsupported+=1
   following=i
 return out,dict(supported_source_queries=supported,unsupported_timing_queries=unsupported)

def source_query_loss(logits,x,lengths,final_targets,interior_targets,use_interiors):
 b,t,_=x.shape;rows=torch.arange(b,device=x.device);anchors=torch.round(x[:,:,8]*127).long();classes=torch.arange(255,device=x.device)[None,None,:];z=list(logits);z[0]=z[0].masked_fill((anchors[:,:,None]+classes-127<0)|(anchors[:,:,None]+classes-127>127),-1e9);loss=0
 for k,h in enumerate(z):
  final=F.cross_entropy(h[rows,lengths.to(x.device)-1],final_targets[:,k],reduction='none')
  if use_interiors:
   y=interior_targets[:,:,k].to(x.device);valid=y>=0;count=valid.sum(-1);ce=F.cross_entropy(h.reshape(-1,h.shape[-1]),y.reshape(-1),ignore_index=-100,reduction='none').reshape(b,t);inside=ce.sum(-1)/count.clamp_min(1);final=torch.where(count>0,(final+inside)*.5,final)
  loss=loss+(1 if k==0 else .3)*final.mean()
 return loss
