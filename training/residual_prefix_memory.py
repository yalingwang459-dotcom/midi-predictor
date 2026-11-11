"""Function-preserving, bounded prefix residual; no decoder or music rules."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .register_written_attack import RegisterWrittenModel

class PrefixBlock(nn.Module):
    def __init__(self, width=96, heads=4):
        super().__init__();self.width=width;self.head_count=heads
        self.norm1=nn.LayerNorm(width);self.qkv=nn.Linear(width,3*width);self.out=nn.Linear(width,width)
        self.norm2=nn.LayerNorm(width);self.ff=nn.Sequential(nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,width))
    def forward(self, x, allowed):
        b,t,d=x.shape;qkv=self.qkv(self.norm1(x)).reshape(b,t,3,self.head_count,d//self.head_count).permute(2,0,3,1,4)
        attention=F.scaled_dot_product_attention(qkv[0],qkv[1],qkv[2],attn_mask=allowed[:,None,:,:],dropout_p=0.)
        x=x+self.out(attention.transpose(1,2).reshape(b,t,d));return x+self.ff(self.norm2(x))

class ResidualPrefixModel(RegisterWrittenModel):
    def __init__(self, durations, waits, mode='history'):
        if mode not in ('token','history'):raise ValueError('Unknown prefix readout mode')
        super().__init__(durations,waits);self.mode=mode;self.memory_in=nn.Linear(31,96)
        self.memory_blocks=nn.ModuleList([PrefixBlock(),PrefixBlock()]);self.memory_norm=nn.LayerNorm(96)
        self.memory_heads=nn.ModuleList([nn.Linear(96,h.out_features) for h in self.heads])
        for head in self.memory_heads:nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
        position=torch.arange(64).float()[:,None];scale=torch.exp(torch.arange(0,96,2).float()*(-math.log(10000)/96));pe=torch.zeros(64,96);pe[:,0::2]=torch.sin(position*scale);pe[:,1::2]=torch.cos(position*scale);self.register_buffer('memory_positions',pe*.1)
    def memory_logits(self,x,lengths):
        b,t,_=x.shape
        if t>64 or (lengths<1).any() or (lengths>t).any():raise ValueError('Invalid bounded observed context')
        embedded=torch.cat([self.pitch(x[:,:,0].long()),self.role(x[:,:,1].long()),x[:,:,2:9]],-1)
        h=self.memory_in(embedded)+self.memory_positions[:t][None,:,:];at=torch.arange(t,device=x.device);valid=at[None,:]<lengths.to(x.device)[:,None]
        base=at[None,:]<=at[:,None] if self.mode=='history' else torch.eye(t,dtype=torch.bool,device=x.device)
        allowed=base[None,:,:].expand(b,-1,-1)&valid[:,None,:]
        # Padded queries are discarded, but retain one real key to prevent all-masked NaNs.
        allowed=allowed.clone();allowed[:,:,0]|=~valid
        for block in self.memory_blocks:h=block(h,allowed)
        last=self.memory_norm(h)[torch.arange(b,device=x.device),lengths.to(x.device)-1]
        return [head(last) for head in self.memory_heads]
    def forward(self,x,lengths):
        residual=self.memory_logits(x,lengths);base=super().forward(x,lengths);return [a+b for a,b in zip(base,residual)]

def from_core(core_state,durations,waits,mode,seed):
    torch.manual_seed(seed);model=ResidualPrefixModel(durations,waits,mode);missing,unexpected=model.load_state_dict(core_state,strict=False)
    if unexpected or any(not key.startswith('memory_') for key in missing):raise ValueError('Core initialization mismatch')
    return model
