"""Function-preserving GRU width expansion, not an output correction."""
import torch
from torch import nn
from .register_written_attack import RegisterWrittenModel

class WiderRegisterModel(RegisterWrittenModel):
 def __init__(self,durations,waits,hidden):
  super().__init__(durations,waits)
  if hidden<48:raise ValueError('Width must preserve parent48units')
  self.hidden=hidden;self.rnn=nn.GRU(31,hidden,batch_first=True);self.heads=nn.ModuleList([nn.Linear(hidden,n) for n in [255,2,durations,waits]])

def warm(state,durations,waits,hidden,seed):
 torch.manual_seed(seed+31000);model=WiderRegisterModel(durations,waits,hidden)
 if hidden==48:model.load_state_dict(state);return model
 out=model.state_dict()
 for name in ['pitch.weight','role.weight']:out[name]=state[name].clone()
 for gate in range(3):
  new=slice(gate*hidden,gate*hidden+48);old=slice(gate*48,(gate+1)*48)
  out['rnn.weight_ih_l0'][new]=state['rnn.weight_ih_l0'][old]
  out['rnn.weight_hh_l0'][new]=0;out['rnn.weight_hh_l0'][new,:48]=state['rnn.weight_hh_l0'][old]
  for name in ['rnn.bias_ih_l0','rnn.bias_hh_l0']:out[name][new]=state[name][old]
 for head in range(4):
  out[f'heads.{head}.weight'].zero_();out[f'heads.{head}.weight'][:,:48]=state[f'heads.{head}.weight'];out[f'heads.{head}.bias']=state[f'heads.{head}.bias'].clone()
 model.load_state_dict(out);return model
