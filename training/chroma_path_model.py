"""Learned relative pitch-class profiles; no inferred-key mask or pitch correction."""
import torch
from torch import nn
from .source_path_model import SourcePathModel

def chroma_profiles(sequences):
 result=[]
 for seq in sequences:
  histogram=torch.zeros(12)
  for event in seq:
   pitch_class=round(event[0]*24)%12
   duration=2**(event[2]*7)-1
   histogram[pitch_class]+=duration
  result.append(histogram/histogram.sum().clamp_min(1e-9))
 return torch.stack(result)
class ChromaPathModel(SourcePathModel):
 def __init__(self,warm=None):
  super().__init__();self.context_chroma=nn.Linear(12,64,bias=False);self.future_chroma=nn.Linear(12,64,bias=False)
  nn.init.zeros_(self.context_chroma.weight);nn.init.zeros_(self.future_chroma.weight)
  if warm is not None:self.load_state_dict(warm,strict=False)
 def embed(self,sequences,side):
  if side not in ('context','future'):raise ValueError('Unknown encoder side')
  base=super().embed(sequences,side);profile=chroma_profiles(sequences);addition=getattr(self,side+'_chroma')(profile)
  return nn.functional.normalize(base+addition,dim=-1)
