"""Equal-capacity meter-on/zero-meter next-attack controls."""
import torch
from torch import nn
from .relative_written_attack import MatchedWrittenAttackModel
class MeterWrittenModel(MatchedWrittenAttackModel):
 def __init__(self,durations,waits):
  super().__init__(durations,waits);self.rnn=nn.GRU(30,48,batch_first=True)
 def forward(self,x,lengths):
  embedded=torch.cat([self.pitch(x[:,:,0].long()),self.role(x[:,:,1].long()),x[:,:,2:3],x[:,:,3:8]],-1)
  packed=nn.utils.rnn.pack_padded_sequence(embedded,lengths.cpu(),batch_first=True,enforce_sorted=False);_,hidden=self.rnn(packed)
  return [head(hidden[-1]) for head in self.heads]
