"""Research model: pitch -> duration -> gap -> velocity, with source teacher forcing."""
import torch
from torch import nn
from .capacity_note_model import CapacityNoteModel
class JointEventModel(CapacityNoteModel):
 def __init__(self):
  super().__init__(160)
  self.pitch_condition=nn.Embedding(128,160)
  self.duration_condition=nn.Embedding(769,160)
  self.gap_condition=nn.Embedding(769,160)
  for layer in (self.pitch_condition,self.duration_condition,self.gap_condition):nn.init.zeros_(layer.weight)
 def forward(self,x,targets=None):
  # Reuse encoder exactly; hook captures its normalized final context.
  box=[]
  handle=self.norm.register_forward_hook(lambda module,args,out:box.append(out))
  try:base=super().forward(x)
  finally:handle.remove()
  h=box[0];lengths=(x[:,:,2]>0).sum(-1);last=x[torch.arange(len(x)),lengths-1,0]
  pitch=(targets[:,0]+last-127) if targets is not None else base[0].argmax(-1)+last-127
  h=h+self.pitch_condition(pitch.clamp(0,127));duration=self.event_heads[1](h)
  d=targets[:,2] if targets is not None else duration[:,1:97].argmax(-1)+1
  h=h+self.duration_condition(d);gap=self.event_heads[0](h)
  g=targets[:,1] if targets is not None else gap[:,:49].argmax(-1)
  velocity=self.event_heads[2](h+self.gap_condition(g))
  return [base[0],gap,duration,velocity]
