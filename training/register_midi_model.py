"""Relative intervals with optional observed absolute register in unused input35."""
from .relative_midi_model import RelativeMidiModel
class RegisterMidiModel(RelativeMidiModel):
 def __init__(self,durations,waits,deltas,register):
  super().__init__(durations,waits,deltas,True);self.register=register
 def embed(self,sequence):
  x=super().embed(sequence)
  if self.register:x[:,35]=(sequence['pitch'].to(x.dtype)-63.5)/63.5
  return x

def register_parent(state):
 result={k:v.clone() for k,v in state.items()};result['rnn.weight_ih_l0'][:,35]=0;return result
