"""Independent next-note predictors; no old output correction, repetition rules or sampler."""
import math
import torch
from torch import nn


class FreshNoteModel(nn.Module):
 def __init__(self,architecture='attention',input_state=None,pitch_representation='absolute'):
  super().__init__()
  if architecture not in ('gru','attention'):raise ValueError('Unknown architecture')
  if pitch_representation not in ('absolute','relative'):raise ValueError('Unknown pitch representation')
  self.pitch_representation=pitch_representation
  self.architecture=architecture
  self.pitch=nn.Embedding(128,24);self.interval=nn.Embedding(255,24);self.duration=nn.Embedding(769,12);self.gap=nn.Embedding(769,12);self.velocity=nn.Embedding(16,8)
  self.meter=nn.Embedding(65,8);self.phase=nn.Embedding(769,8);self.timing_projection=nn.Linear(16,80,bias=False)
  if input_state is not None:
   for name in ('pitch','interval','duration','gap','velocity','meter','phase','timing_projection'):
    self.get_submodule(name).load_state_dict({k.removeprefix(name+'.'):v for k,v in input_state.items() if k.startswith(name+'.')},strict=True)
  position=torch.arange(64).float()[:,None];scale=torch.exp(torch.arange(0,80,2).float()*(-math.log(10000)/80));pe=torch.zeros(64,80);pe[:,0::2]=torch.sin(position*scale);pe[:,1::2]=torch.cos(position*scale);self.register_buffer('positions',pe)
  if architecture=='gru':self.encoder=nn.GRU(80,80,num_layers=2,batch_first=True,dropout=.1)
  else:self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(80,4,dim_feedforward=240,dropout=.1,batch_first=True,norm_first=True),2,enable_nested_tensor=False)
  self.norm=nn.LayerNorm(80);self.absolute_pitch=nn.Linear(80,128 if pitch_representation=='absolute' else 255);self.event_heads=nn.ModuleList(nn.Linear(80,n) for n in (769,769,16))
 def forward(self,x):
  lengths=(x[:,:,2]>0).sum(-1)
  if (lengths==0).any():raise ValueError('Empty observed context')
  embedded=torch.cat([layer(x[:,:,i]) for i,layer in enumerate((self.pitch,self.interval,self.duration,self.gap,self.velocity))],-1)
  embedded=embedded+self.timing_projection(torch.cat((self.meter(x[:,:,5]),self.phase(x[:,:,6])),-1))+self.positions
  if self.architecture=='gru':
   _,hidden=self.encoder(nn.utils.rnn.pack_padded_sequence(embedded,lengths.cpu(),batch_first=True,enforce_sorted=False));h=hidden[-1]
  else:
   valid=torch.arange(64,device=x.device)[None,:]<lengths[:,None];states=self.encoder(embedded,src_key_padding_mask=~valid);h=states[torch.arange(len(x),device=x.device),lengths-1]
  h=self.norm(h);absolute=self.absolute_pitch(h);last=x[torch.arange(len(x),device=x.device),lengths-1,0:1];pitch=last+torch.arange(255,device=x.device)[None,:]-127
  interval=absolute.gather(1,pitch.clamp(0,127)) if self.pitch_representation=='absolute' else absolute;interval=interval.masked_fill((pitch<0)|(pitch>127),-1e9)
  return [interval,*[head(h) for head in self.event_heads]]
