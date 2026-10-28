"""Research-only matched encoder width models with common80-dimensional inputs."""
import math
import torch
from torch import nn
from .fresh_note_model import FreshNoteModel

class CapacityNoteModel(FreshNoteModel):
    def __init__(self,width=80,input_state=None):
        if width not in (80,160):
            raise ValueError('Unsupported research width')
        super().__init__('attention',input_state)
        self.width=width
        self.input_projection=nn.Linear(80,width,bias=False)
        with torch.no_grad():
            self.input_projection.weight.copy_(torch.eye(80).repeat(width//80,1)/math.sqrt(width//80))
        position=torch.arange(64).float()[:,None]
        scale=torch.exp(torch.arange(0,width,2).float()*(-math.log(10000)/width))
        pe=torch.zeros(64,width);pe[:,0::2]=torch.sin(position*scale);pe[:,1::2]=torch.cos(position*scale)
        self.positions=pe/math.sqrt(width//80)
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(width,width//20,dim_feedforward=3*width,dropout=.1,batch_first=True,norm_first=True),2,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(width)
        self.absolute_pitch=nn.Linear(width,128)
        self.event_heads=nn.ModuleList(nn.Linear(width,n) for n in (769,769,16))

    def forward(self,x):
        lengths=(x[:,:,2]>0).sum(-1)
        if (lengths==0).any():
            raise ValueError('Empty observed context')
        embedded=torch.cat([layer(x[:,:,i]) for i,layer in enumerate((self.pitch,self.interval,self.duration,self.gap,self.velocity))],-1)
        embedded=embedded+self.timing_projection(torch.cat((self.meter(x[:,:,5]),self.phase(x[:,:,6])),-1))
        embedded=self.input_projection(embedded)+self.positions
        valid=torch.arange(64,device=x.device)[None,:]<lengths[:,None]
        states=self.encoder(embedded,src_key_padding_mask=~valid)
        h=self.norm(states[torch.arange(len(x),device=x.device),lengths-1])
        absolute=self.absolute_pitch(h)
        last=x[torch.arange(len(x),device=x.device),lengths-1,0:1]
        pitch=last+torch.arange(255,device=x.device)[None,:]-127
        interval=absolute.gather(1,pitch.clamp(0,127)).masked_fill((pitch<0)|(pitch>127),-1e9)
        return [interval,*[head(h) for head in self.event_heads]]
