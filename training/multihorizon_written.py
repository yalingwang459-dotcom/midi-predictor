"""Source-future auxiliary labels, never future-conditioned inference."""
import torch
from torch import nn
from .relative_written_attack import MatchedWrittenAttackModel
HORIZONS=(2,4,8)
def future_targets(rows):
 """Follow verified within-line observed->target links; never cross work/line."""
 links={}
 for row in rows:
  key=(row['canonical_work'],row['source_line'],row['source_previous_event_index'])
  if key in links:raise ValueError('Ambiguous source next-attack link')
  links[key]=row
 result=[]
 for row in rows:
  anchor=row['observed'][-1]['pitch'];current=row;labels=[0]*len(HORIZONS);valid=[False]*len(HORIZONS)
  for distance in range(1,max(HORIZONS)+1):
   if distance in HORIZONS:
    k=HORIZONS.index(distance);labels[k]=current['target']['pitch']-anchor+127;valid[k]=True
   key=(row['canonical_work'],row['source_line'],current['source_target_event_index']);following=links.get(key)
   if following is None:break
   if following['observed'][-1]!=current['target']:raise ValueError('Source link does not preserve attack')
   current=following
  result.append((labels,valid))
 return result

class MultiHorizonWrittenModel(MatchedWrittenAttackModel):
 def __init__(self,durations,waits):
  super().__init__(durations,waits);self.future_heads=nn.ModuleList(nn.Linear(48,255) for _ in HORIZONS)
 def encode(self,x,lengths):
  embedded=torch.cat([self.pitch(x[:,:,0].long()),self.role(x[:,:,1].long()),x[:,:,2:3]],-1)
  packed=nn.utils.rnn.pack_padded_sequence(embedded,lengths.cpu(),batch_first=True,enforce_sorted=False);_,hidden=self.rnn(packed);return hidden[-1]
 def forward(self,x,lengths):
  h=self.encode(x,lengths);return [head(h) for head in self.heads]
 def forward_with_future(self,x,lengths):
  h=self.encode(x,lengths);return [head(h) for head in self.heads],[head(h) for head in self.future_heads]

def physical_mask(logits,anchors):
 pitches=anchors[:,None]+torch.arange(255,device=logits.device)[None,:]-127
 return logits.masked_fill((pitches<0)|(pitches>127),-1e9)
