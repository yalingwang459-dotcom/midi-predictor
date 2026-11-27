"""Learned causal forecast/readout coupling with zero and random-feature controls."""
import torch
from training.future_phrase_v361 import FuturePhraseModel
class ForecastFusionModel(FuturePhraseModel):
 def __init__(self,durations,waits,seed,mode):
  super().__init__(durations,waits);assert mode in ('zero','generic','forecast');self.mode=mode;self.fusion=torch.nn.Linear(512,256,bias=False);torch.nn.init.zeros_(self.fusion.weight);g=torch.Generator().manual_seed(seed+363000);self.register_buffer('generic_weight',torch.randn(4,255,256,generator=g)*.02)
 def encode_base(self,pitch,interval,numeric,lengths,progress=None):return super().encode(pitch,interval,numeric,lengths,progress)
 def connection_features(self,h,last):
  index=torch.arange(128)[None]-last[:,None]+127;future=torch.cat([z.softmax(-1) for z in self.future_logits(h,last)],1);generic=torch.cat([(h@w.T).gather(1,index).softmax(-1) for w in self.generic_weight],1)
  def normalize(x):
   x=x-1/128;return x/x.square().mean(1,keepdim=True).sqrt().clamp_min(1e-6)
  return normalize(future),normalize(generic)
 def fuse(self,h,last):
  forecast,generic=self.connection_features(h,last);x=torch.zeros_like(forecast) if self.mode=='zero' else generic if self.mode=='generic' else forecast
  return h+self.fusion(x)
 def encode(self,pitch,interval,numeric,lengths,progress=None):
  h=self.encode_base(pitch,interval,numeric,lengths,progress);return self.fuse(h,pitch[torch.arange(len(lengths)),lengths-1])
def make(vocab,state,seed,mode):
 m=ForecastFusionModel(len(vocab['duration_quarters']),len(vocab['wait_quarters']),seed,mode);s=dict(state)
 for name in ('fusion.weight','generic_weight'):
  if name not in s:s[name]=m.state_dict()[name]
 m.load_state_dict(s,strict=True);return m
