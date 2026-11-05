"""Small causal written-attack pilot, not an installed MIDI backend."""
import math
from fractions import Fraction
import torch
from torch import nn
ROLES={'note':0,'grace':1,'rest':2,'skip':3,'multirest':4}
def observed_features(tokens,last_only=False):
 tokens=tokens[-1:] if last_only else tokens[-64:]
 if not tokens:raise ValueError('Empty observed input')
 if any(set(t)!={'role','pitch','written_duration_quarters'} for t in tokens):raise ValueError('Unexpected observed field')
 x=[]
 for t in tokens:
  duration=Fraction(t['written_duration_quarters'])
  if duration<=0:raise ValueError('Nonpositive duration')
  x.append([128 if t['pitch'] is None else t['pitch'],ROLES[t['role']],math.log1p(float(duration))])
 return x
class WrittenAttackModel(nn.Module):
 def __init__(self,durations,waits):
  super().__init__();self.pitch=nn.Embedding(129,16);self.role=nn.Embedding(6,8);self.rnn=nn.GRU(25,48,batch_first=True);self.heads=nn.ModuleList([nn.Linear(48,n) for n in [128,2,durations,waits]])
 def forward(self,x,lengths):
  embedded=torch.cat([self.pitch(x[:,:,0].long()),self.role(x[:,:,1].long()),x[:,:,2:3]],-1)
  packed=nn.utils.rnn.pack_padded_sequence(embedded,lengths.cpu(),batch_first=True,enforce_sorted=False);_,hidden=self.rnn(packed)
  return [head(hidden[-1]) for head in self.heads]
