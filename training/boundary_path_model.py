"""Research source-path encoder retaining both beginning and end of candidates."""
import torch
from torch import nn
from .source_path_model import SourcePathModel,padded
class BoundaryPathModel(SourcePathModel):
 def __init__(self,warm=None):
  super().__init__();self.future_reverse=nn.GRU(5,64,2,batch_first=True);self.fproj_pair=nn.Linear(128,64)
  if warm is not None:
   self.load_state_dict(warm,strict=False);self.future_reverse.load_state_dict(self.future.state_dict())
   with torch.no_grad():self.fproj_pair.weight.zero_();self.fproj_pair.weight[:,:64].copy_(self.fproj.weight);self.fproj_pair.bias.copy_(self.fproj.bias)
 def embed(self,sequences,side):
  if side=='context':return super().embed(sequences,side)
  if side!='future':raise ValueError('Unknown encoder side')
  x,lengths=padded(sequences);_,h=self.future(nn.utils.rnn.pack_padded_sequence(x,lengths,batch_first=True,enforce_sorted=False));rev,rl=padded([list(reversed(s)) for s in sequences]);_,rh=self.future_reverse(nn.utils.rnn.pack_padded_sequence(rev,rl,batch_first=True,enforce_sorted=False));return nn.functional.normalize(self.fproj_pair(torch.cat([h[-1],rh[-1]],dim=-1)),dim=-1)
