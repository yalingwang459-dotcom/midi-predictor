"""Observed-prefix relative pitch coordinates; no key, target or decoder rule."""
import math
import torch
from torch import nn
from .residual_prefix_memory import ResidualPrefixModel

def pitch_code(x,lengths,encoding):
    if encoding not in ('wide','octave'):raise ValueError('Unknown observed pitch encoding')
    b,t,_=x.shape
    if not 1<=t<=64 or (lengths<1).any() or (lengths>t).any():raise ValueError('Invalid observed context')
    n=lengths.to(x.device);valid=torch.arange(t,device=x.device)[None,:]<n[:,None]
    pitched=valid & (x[:,:,1]>=0) & (x[:,:,1]<2)
    if not pitched[torch.arange(b,device=x.device),n-1].all():raise ValueError('Observed context must end in attack')
    # Stored normalized register contains the actual MIDI integer, even when the
    # adjacent-interval field is255at the first attack. Do not mistake it for rest.
    anchor=torch.round(x[torch.arange(b,device=x.device),n-1,8]*127)
    pitch=torch.where(pitched,torch.round(x[:,:,8]*127),anchor[:,None])
    delta=pitch-anchor[:,None];period=256 if encoding=='wide' else 12
    phase=torch.remainder(delta,period)*(2*math.pi/period)
    return torch.stack([torch.sin(phase),torch.cos(phase)],-1)*pitched[:,:,None]

class RelativePitchCodeModel(ResidualPrefixModel):
    def __init__(self,durations,waits,encoding):
        if encoding not in ('wide','octave'):raise ValueError('Unknown observed pitch encoding')
        super().__init__(durations,waits,'history');self.encoding=encoding
        self.memory_code=nn.Linear(2,96,bias=False);nn.init.zeros_(self.memory_code.weight)
    def memory_logits(self,x,lengths):
        code=pitch_code(x,lengths,self.encoding);b,t,_=x.shape
        embedded=torch.cat([self.pitch(x[:,:,0].long()),self.role(x[:,:,1].long()),x[:,:,2:9]],-1)
        h=self.memory_in(embedded)+self.memory_positions[:t][None,:,:]+self.memory_code(code)
        at=torch.arange(t,device=x.device);valid=at[None,:]<lengths.to(x.device)[:,None]
        allowed=(at[None,:]<=at[:,None])[None,:,:].expand(b,-1,-1)&valid[:,None,:]
        allowed=allowed.clone();allowed[:,:,0]|=~valid
        for block in self.memory_blocks:h=block(h,allowed)
        last=self.memory_norm(h)[torch.arange(b,device=x.device),lengths.to(x.device)-1]
        return [head(last) for head in self.memory_heads]

def upgrade(state,durations,waits,encoding):
    model=RelativePitchCodeModel(durations,waits,encoding)
    missing,unexpected=model.load_state_dict(state,strict=False)
    if missing!=['memory_code.weight'] or unexpected:raise ValueError('Expected original full prefix state')
    return model
