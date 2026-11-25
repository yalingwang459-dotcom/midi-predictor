"""Research-only fully isolated pitch path; identical-input rhythm stays frozen.
Use isolated_queries for batches; the legacy one-GRU helper is invalid here.
"""
import copy
import torch
from torch import nn
from .batched_midi_queries import query_histories
class IsolatedPitchModel(nn.Module):
 def __init__(self,parent):
  super().__init__();self.rhythm=copy.deepcopy(parent).requires_grad_(False);self.pitch=copy.deepcopy(parent);self.pitch.heads=nn.ModuleList([self.pitch.heads[0]]);self.rhythm.eval()
 def train(self,mode=True):
  super().train(mode);self.rhythm.eval();return self
 def queries(self,sequence,indices,visible):
  with torch.no_grad():r=self.rhythm.queries(sequence,indices,visible)
  return self.pitch.queries(sequence,indices,visible)+r[1:]
 def cache_init(self,history):
  with torch.no_grad():rc,r=self.rhythm.cache_init(history)
  pc,p=self.pitch.cache_init(history);return dict(rhythm=rc,pitch=pc),p+r[1:]
 def cache_query(self,cache):
  with torch.no_grad():r=self.rhythm.cache_query(cache['rhythm'])
  return self.pitch.cache_query(cache['pitch'])+r[1:]
 def cache_advance(self,cache,event,observed_previous_duration='UNCHANGED'):
  with torch.no_grad():rc,r=self.rhythm.cache_advance(cache['rhythm'],event,observed_previous_duration)
  pc,p=self.pitch.cache_advance(cache['pitch'],event,observed_previous_duration);return dict(rhythm=rc,pitch=pc),p+r[1:]
def isolated_queries(model,prepared):
 with torch.no_grad():r=query_histories(model.rhythm,prepared)
 return query_histories(model.pitch,prepared)+r[1:]
