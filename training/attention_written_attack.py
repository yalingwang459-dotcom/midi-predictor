"""Small causal attention alternative; shared source features and next-attack heads."""
import math
import torch
from torch import nn
from .meter_written_attack import MeterWrittenModel
class AttentionWrittenModel(MeterWrittenModel):
 def __init__(self,durations,waits):
  # Match initialization of shared pitch/role/head modules to the GRU seed.
  super().__init__(durations,waits);del self.rnn
  self.input_projection=nn.Linear(30,32)
  layer=nn.TransformerEncoderLayer(32,4,69,dropout=0.,activation='gelu',batch_first=True,norm_first=True)
  self.encoder=nn.TransformerEncoder(layer,1,enable_nested_tensor=False);self.norm=nn.LayerNorm(32);self.output_projection=nn.Linear(32,48)
  position=torch.arange(64).float()[:,None];scale=torch.exp(torch.arange(0,32,2).float()*(-math.log(10000)/32));pe=torch.zeros(64,32);pe[:,0::2]=torch.sin(position*scale);pe[:,1::2]=torch.cos(position*scale);self.register_buffer('positions',pe*.1)
 def forward(self,x,lengths,all_positions=False):
  if x.shape[1]>64 or (lengths<1).any():raise ValueError('Invalid observed context length')
  embedded=torch.cat([self.pitch(x[:,:,0].long()),self.role(x[:,:,1].long()),x[:,:,2:3],x[:,:,3:8]],-1);h=self.input_projection(embedded)+self.positions[:x.shape[1]][None,:,:];count=x.shape[1];mask=torch.triu(torch.ones(count,count,dtype=torch.bool,device=x.device),diagonal=1);padding=torch.arange(count,device=x.device)[None,:]>=lengths[:,None];h=self.output_projection(self.norm(self.encoder(h,mask=mask,src_key_padding_mask=padding)))
  if not all_positions:h=h[torch.arange(len(x),device=x.device),lengths-1]
  return [head(h) for head in self.heads]
