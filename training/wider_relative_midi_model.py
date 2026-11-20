"""Relative MIDI input with matched warm-growth GRU capacity, no decoder change."""
from torch import nn
from .relative_midi_model import RelativeMidiModel

class WiderRelativeMidiModel(RelativeMidiModel):
 def __init__(self,durations,waits,deltas,hidden):
  if type(hidden) is not int or hidden<48:raise ValueError('Cannot shrink relative MIDI memory')
  super().__init__(durations,waits,deltas,True);self.rnn=nn.GRU(36,hidden,batch_first=True);self.heads=nn.ModuleList(nn.Linear(hidden,n) for n in (255,2,durations,waits,deltas))
