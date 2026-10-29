"""Research: shared context encoder supervised by eight genuine future events."""
import torch
from torch import nn
from .capacity_note_model import CapacityNoteModel
class PhraseFutureModel(CapacityNoteModel):
 def __init__(self):
  super().__init__(160);self.horizon=nn.Embedding(8,160);nn.init.zeros_(self.horizon.weight)
 def forward(self,x,all_futures=False):
  if not all_futures:return [v[:,0] for v in self.forward(x,True)]
  captured=[];hook=self.norm.register_forward_hook(lambda module,args,out:captured.append(out))
  try:super().forward(x)
  finally:hook.remove()
  h=captured[0][:,None,:]+self.horizon.weight[None,:,:];lengths=(x[:,:,2]>0).sum(-1);last=x[torch.arange(len(x),device=x.device),lengths-1,0]
  absolute=self.absolute_pitch(h);p=last[:,None]+torch.arange(255,device=x.device)[None,:]-127
  interval=absolute.gather(2,p[:,None,:].expand(-1,8,-1).clamp(0,127)).masked_fill(((p<0)|(p>127))[:,None,:],-1e9)
  return [interval,*[head(h) for head in self.event_heads]]
