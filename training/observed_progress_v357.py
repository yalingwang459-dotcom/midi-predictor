"""Learned observed repetition progress; no pitch exclusion or forced transition."""
import math
from fractions import Fraction
import torch
from training.wide_note_model_v336 import WideNoteModel

def array_progress(pitch,numeric,lengths):
 positions=torch.arange(pitch.shape[1])[None];valid=positions<lengths[:,None];last=pitch[torch.arange(len(lengths)),lengths-1];different=valid&(pitch!=last[:,None]);start=torch.where(different,positions,torch.full_like(positions,-1)).amax(1)+1;run=valid&(positions>=start[:,None]);count=lengths-start;duration=torch.expm1(numeric[:,:,0]);wait=torch.expm1(numeric[:,:,1]);elapsed=(duration*run).sum(1)+(wait*(run&(positions>start[:,None]))).sum(1)
 return torch.stack([torch.log1p(count.float()),torch.log1p(elapsed)],1)

def history_progress(history):
 last=history[-1]['pitch'];start=len(history)-1
 while start and history[start-1]['pitch']==last:start-=1
 run=history[start:];duration=torch.tensor([math.log1p(float(Fraction(x['duration_quarters']))) for x in run]);wait=torch.tensor([0. if j==0 else math.log1p(float(Fraction(x['wait_quarters']))) for j,x in enumerate(run)]);elapsed=duration.expm1().sum()+wait.expm1().sum()
 return torch.stack([torch.log1p(torch.tensor(float(len(run)))),torch.log1p(elapsed)])[None]

class ProgressNoteModel(WideNoteModel):
 def __init__(self,durations,waits,enabled):
  super().__init__(durations,waits,256);self.progress=torch.nn.Linear(2,256,bias=False);torch.nn.init.zeros_(self.progress.weight);self.enabled=enabled
 def encode(self,pitch,interval,numeric,lengths,progress=None):
  h=super().encode(pitch,interval,numeric,lengths)
  if progress is None:progress=array_progress(pitch,numeric,lengths)
  if not self.enabled:progress=torch.zeros_like(progress)
  return h+self.progress(progress)
