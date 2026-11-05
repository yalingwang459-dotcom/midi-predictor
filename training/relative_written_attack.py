"""Matched absolute/relative causal representations, with only MIDI-bound masks."""
from .written_attack_model import WrittenAttackModel,observed_features
import torch
from torch import nn

def representation_features(tokens,representation,last_only=False):
 if representation not in ('absolute','relative'):raise ValueError('Unknown representation')
 anchor=tokens[-1]['pitch']
 if anchor is None or not 0<=anchor<=127:raise ValueError('Observed prefix must end in attack')
 selected=tokens[-1:] if last_only else tokens[-64:];base=observed_features(selected)
 for feature,token in zip(base,selected):
  feature[0]=255 if token['pitch'] is None else token['pitch'] if representation=='absolute' else token['pitch']-anchor+127
 return base

class MatchedWrittenAttackModel(WrittenAttackModel):
 def __init__(self,durations,waits):
  super().__init__(durations,waits)
  self.pitch=nn.Embedding(256,16);self.heads[0]=nn.Linear(48,255)

def masked_heads(model,x,lengths,anchors,representation):
 z=model(x,lengths);classes=torch.arange(255,device=x.device)[None,:]
 pitches=classes if representation=='absolute' else anchors[:,None]+classes-127
 z[0]=z[0].masked_fill((pitches<0)|(pitches>127),-1e9)
 return z
