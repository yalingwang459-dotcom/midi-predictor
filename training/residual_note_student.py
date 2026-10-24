"""Function-preserving compact residual students; frozen verified warm-start note model."""
import torch
from torch import nn
from .exposure_note_model import ExposureNoteModel

class ResidualNoteStudent(nn.Module):
    def __init__(self,base_state,hidden=256):
        super().__init__()
        if hidden not in (128,256):raise ValueError('Unreviewed student width')
        self.hidden=hidden;self.base=ExposureNoteModel();self.base.load_state_dict(base_state,strict=True)
        self.base.requires_grad_(False);self.base.eval()
        self.adapter=nn.GRU(80,hidden,num_layers=2,batch_first=True,dropout=.1)
        self.residual_heads=nn.ModuleList(nn.Linear(hidden,n) for n in (255,769,769,16))
        for head in self.residual_heads:nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
    def train(self,mode=True):
        super().train(mode);self.base.eval();return self
    def forward(self,x):
        with torch.no_grad():
            baseline=self.base(x)
            embedded=torch.cat([layer(x[:,:,i]) for i,layer in enumerate(
                (self.base.pitch,self.base.interval,self.base.duration,self.base.gap,self.base.velocity))],-1)
            embedded=embedded+self.base.timing_projection(torch.cat((self.base.meter(x[:,:,5]),self.base.phase(x[:,:,6])),-1))
        lengths=(x[:,:,2]>0).sum(-1)
        if (lengths==0).any():raise ValueError('Empty context')
        packed=nn.utils.rnn.pack_padded_sequence(embedded,lengths.cpu(),batch_first=True,enforce_sorted=False)
        _,hidden=self.adapter(packed)
        outputs=[a+head(hidden[-1]) for a,head in zip(baseline,self.residual_heads)]
        pitch=x[torch.arange(len(x),device=x.device),lengths-1,0:1]
        actual=pitch+torch.arange(255,device=x.device)[None,:]-127
        outputs[0]=outputs[0].masked_fill((actual<0)|(actual>127),-1e9)
        return outputs
