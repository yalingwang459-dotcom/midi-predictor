"""Matched absolute/interval input models; raw five-head decoder unchanged."""
import torch
from torch import nn
from .capacity_studio_model import CapacityStudioModel

class RelativeMidiModel(CapacityStudioModel):
 def __init__(self,durations,waits,deltas,relative):
  super().__init__(durations,waits,deltas,48)
  self.pitch=nn.Embedding(256,16);self.relative=relative
 def embed(self,sequence):
  if not self.relative:return super().embed(sequence)
  p=sequence['pitch'];previous=torch.roll(p,1);known=sequence['timing'][:,1].bool()
  tokens=torch.where(known,p-previous+127,torch.full_like(p,255))
  if (tokens<0).any() or (tokens>255).any():raise ValueError('Invalid relative pitch observation')
  return super().embed({**sequence,'pitch':tokens})
