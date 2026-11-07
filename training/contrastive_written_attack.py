"""Auxiliary source-future contrast; normal prediction has no future input/bank."""
import torch
from torch import nn
from torch.nn import functional as F
from .meter_written_attack import MeterWrittenModel
class ContrastiveWrittenModel(MeterWrittenModel):
 def __init__(self,durations,waits,descriptor_size=40):
  super().__init__(durations,waits);self.context_projection=nn.Linear(48,descriptor_size)
 def encode(self,x,lengths):
  embedded=torch.cat([self.pitch(x[:,:,0].long()),self.role(x[:,:,1].long()),x[:,:,2:3],x[:,:,3:8]],-1);packed=nn.utils.rnn.pack_padded_sequence(embedded,lengths.cpu(),batch_first=True,enforce_sorted=False);_,hidden=self.rnn(packed);return hidden[-1]
 def forward(self,x,lengths):
  h=self.encode(x,lengths);return [head(h) for head in self.heads]
 def forward_with_context(self,x,lengths):
  h=self.encode(x,lengths);return [head(h) for head in self.heads],self.context_projection(h)

def association_loss(context_vectors,source_descriptors,keys,temperature=.1):
 if len(keys)!=len(context_vectors) or len(keys)!=len(source_descriptors):raise ValueError('Pair batch mismatch')
 if len(keys)<2:return context_vectors.sum()*0
 z=F.normalize(context_vectors,dim=-1);targets=F.normalize(source_descriptors.detach(),dim=-1);scores=z@targets.T/temperature;positive=torch.tensor([[a==b for b in keys] for a in keys],dtype=torch.bool,device=scores.device)
 return (torch.logsumexp(scores,dim=-1)-torch.logsumexp(scores.masked_fill(~positive,-torch.inf),dim=-1)).mean()
