"""Learned repeat/change calibration; no repetition ban or inference-time cap."""
import math
import torch
from torch import nn
from .exposure_note_model import ExposureNoteModel
from .temporal_note_model import TemporalNoteModel


def repeat_state_features(x):
 lengths=(x[:,:,2]>0).sum(-1)
 if (lengths==0).any():raise ValueError('Empty observed context')
 idx=torch.arange(len(x),device=x.device);positions=torch.arange(64,device=x.device)[None,:];last=x[idx,lengths-1]
 valid=positions<lengths[:,None];different=(x[:,:,0]!=last[:,0:1])&valid
 start=torch.where(different,positions,-1).max(-1).values+1;run=lengths-start
 suffix=(positions>=start[:,None])&valid;span=((x[:,:,2]+x[:,:,3])*suffix).sum(-1)-x[idx,start,3]
 meter=last[:,5];numerator=(meter-1).clamp_min(0)//4+1;denoms=torch.tensor([2,4,8,16],device=x.device);denominator=denoms[(meter-1).clamp_min(0)%4];bar=numerator*96/denominator
 phase=last[:,6].float()/bar;prior=x[idx,(lengths-8).clamp_min(0),0];contour=(last[:,0]-prior).float()/24
 return torch.stack((torch.log1p(run.float())/math.log(65),torch.log1p(span.float()/24)/math.log(65),last[:,2].float()/96,last[:,3].float()/48,phase,torch.sin(2*math.pi*phase),torch.cos(2*math.pi*phase),contour.clamp(-1,1)),-1)


class RepeatDecisionModel(nn.Module):
 def __init__(self,state,use_features=True):
  super().__init__();self.base=ExposureNoteModel();self.base.load_state_dict(state,strict=True);self.base.requires_grad_(False);self.base.eval();self.use_features=use_features
  self.decision=nn.Sequential(nn.Linear(136,32),nn.Tanh(),nn.Linear(32,1));nn.init.zeros_(self.decision[-1].weight);nn.init.zeros_(self.decision[-1].bias)
 def train(self,mode=True):super().train(mode);self.base.eval();return self
 def forward(self,x,return_decision=False):
  with torch.no_grad():out,hidden=TemporalNoteModel.forward(self.base,x,return_hidden=True)
  explicit=repeat_state_features(x) if self.use_features else torch.zeros(len(x),8,device=x.device)
  change=self.decision(torch.cat((hidden,explicit),-1)).squeeze(-1);pitch=out[0].clone();pitch[:,127]+=change
  if return_decision:
   other=torch.cat((out[0][:,:127],out[0][:,128:]),-1)
   return out[0][:,127]-torch.logsumexp(other,-1)+change
  return [pitch,*out[1:]]
