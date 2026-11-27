"""Training-only real-future pitch heads; ordinary next-note inference remains unchanged."""
import torch
from training.observed_progress_v357 import ProgressNoteModel
HORIZONS=(2,4,8,16)
class FuturePhraseModel(ProgressNoteModel):
 def __init__(self,durations,waits):
  super().__init__(durations,waits,True);self.future_pitch=torch.nn.ModuleList([torch.nn.Linear(256,255) for _ in HORIZONS])
 def future_logits(self,h,last):
  indices=torch.arange(128)[None]-last[:,None]+127
  return [head(h).gather(1,indices) for head in self.future_pitch]

def make(vocab,state):
 m=FuturePhraseModel(len(vocab['duration_quarters']),len(vocab['wait_quarters']));s=dict(state)
 for j in range(4):
  for part in ('weight','bias'):
   key=f'future_pitch.{j}.{part}'
   if key not in s:s[key]=s[f'interval.{part}'].clone()
 m.load_state_dict(s,strict=True);return m
