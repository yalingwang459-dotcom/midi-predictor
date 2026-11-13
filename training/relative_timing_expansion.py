"""Shared semantic timing-head expansion; source vocabularies must be TRAIN-only."""
import torch
from .relative_pitch_code import RelativePitchCodeModel

def expand_relative_state(state,old_durations,old_waits,durations,waits):
 model=RelativePitchCodeModel(len(durations),len(waits),'wide');out={k:v.clone() for k,v in state.items()}
 for head,old,new in [(2,old_durations,durations),(3,old_waits,waits)]:
  if new[0]!='UNKNOWN' or len(set(new))!=len(new) or not set(old)<=set(new):raise ValueError('Invalid semantic vocabulary')
  for prefix in ['heads','memory_heads']:
   for suffix in ['weight','bias']:
    key=f'{prefix}.{head}.{suffix}';shape=(len(new),)+state[key].shape[1:];value=torch.zeros(shape,dtype=state[key].dtype)
    for i,label in enumerate(old):value[new.index(label)]=state[key][i]
    out[key]=value
 model.load_state_dict(out);return model
