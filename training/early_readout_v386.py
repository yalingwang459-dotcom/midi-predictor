"""Matched extra capacity: final-state readout versus mean of genuine older GRU outputs."""
import torch
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence
from training.history_window_v383 import HistoryWindowModel
from training.observed_progress_v357 import array_progress
class EarlyReadoutModel(HistoryWindowModel):
 def __init__(self,vocab,seed,arm):
  super().__init__(vocab,seed,64);assert arm in ('control','memory');self.arm=arm;self.memory_readout=torch.nn.Linear(256,256,bias=False);torch.nn.init.zeros_(self.memory_readout.weight)
 def encode_base(self,pitch,interval,numeric,lengths,progress=None):
  width=pitch.shape[1];positions=(torch.arange(width)[None]-(lengths[:,None]-16).clamp_min(0)).remainder(16);x=self.input(torch.cat([self.pitch_emb(pitch),self.interval_emb(interval),self.numeric(numeric)],-1)).tanh()+self.position(positions);packed,h=self.rnn(pack_padded_sequence(x,lengths,batch_first=True,enforce_sorted=False));outputs,_=pad_packed_sequence(packed,batch_first=True,total_length=width);older=(lengths-16).clamp_min(0);mask=torch.arange(width)[None]<older[:,None];mean=(outputs*mask[:,:,None]).sum(1)/older.clamp_min(1)[:,None];context=torch.where((older>0)[:,None],mean,h[-1]);context=context if self.arm=='memory' else h[-1]
  if progress is None:progress=array_progress(pitch,numeric,lengths)
  if not self.enabled:progress=torch.zeros_like(progress)
  return h[-1]+self.memory_readout(context)+self.progress(progress)
def make(vocab,state,seed,arm):
 model=EarlyReadoutModel(vocab,seed,arm);s=dict(state)
 if 'memory_readout.weight' not in s:s['memory_readout.weight']=model.memory_readout.weight.detach().clone()
 model.load_state_dict(s,strict=True);return model
