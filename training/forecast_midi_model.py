"""Own predicted horizon-displacement distribution feeds native next-note logits."""
import torch
from torch import nn
from torch.nn import functional as F
from .relative_midi_model import RelativeMidiModel

class ForecastMidiModel(RelativeMidiModel):
 def __init__(self,durations,waits,deltas,conditioned):
  super().__init__(durations,waits,deltas,True);self.conditioned=conditioned;self.heads.append(nn.Linear(48,255));self.forecast_embedding=nn.Parameter(torch.randn(255,16));self.forecast_readouts=nn.ModuleList(nn.Linear(16,n,bias=False) for n in (255,2,durations,waits,deltas))
  for head in self.forecast_readouts:nn.init.zeros_(head.weight)
 def event_logits(self,raw):
  if len(raw)!=6:raise ValueError('Five native heads and horizon forecast required')
  weights=raw[5].softmax(-1) if self.conditioned else torch.ones_like(raw[5])/255
  embedded=weights@self.forecast_embedding
  return [raw[k]+head(embedded) for k,head in enumerate(self.forecast_readouts)]
 def queries(self,sequence,indices,visible):return self.event_logits(super().queries(sequence,indices,visible))
 def cache_query(self,cache):return self.event_logits(super().cache_query(cache))

def expand_forecast_parent(state,model):
 out=model.state_dict();allowed={'forecast_embedding','heads.5.weight','heads.5.bias'}|{f'forecast_readouts.{k}.weight' for k in range(5)}
 if set(out)-set(state)!=allowed:raise ValueError('Unexpected forecast parameters')
 for k,v in state.items():
  if k not in out or out[k].shape!=v.shape:raise ValueError('Unexpected parent shape')
  out[k]=v.clone()
 return out

def forecast_labels(line,indices,horizon=8):
 targets=[];valid=[]
 for i in indices:
  j=i+horizon;ok=j<len(line['notes']);valid.append(ok);targets.append(line['notes'][j]['pitch']-line['notes'][i]['pitch']+127 if ok else -100)
 return torch.tensor(targets,dtype=torch.long),torch.tensor(valid,dtype=torch.bool)

def forecast_loss(raw,target,mask):
 return F.cross_entropy(raw[mask],target[mask]) if mask.any() else raw.sum()*0
