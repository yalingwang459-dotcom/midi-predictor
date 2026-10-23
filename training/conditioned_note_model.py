"""Research model conditioned on source-known context, not inferred composition laws."""
import torch
from torch import nn
from .interval_note_model import IntervalNoteModel,dataset
from .score_conditions import UNKNOWN

class ConditionedNoteModel(IntervalNoteModel):
    def __init__(self):
        super().__init__()
        self.conditions=nn.ModuleList([nn.Embedding(size,dim) for size,dim in [(16,8),(3,4),(65,8),(386,12),(3,4),(4097,16)]])
        self.rnn=nn.GRU(132,128,num_layers=2,batch_first=True,dropout=.1)
    def forward(self,x,c):
        note=torch.cat([layer(x[:,:,i]) for i,layer in enumerate((self.pitch,self.interval,self.duration,self.gap,self.velocity))],dim=-1)
        known=torch.cat([layer(c[:,:,i]) for i,layer in enumerate(self.conditions)],dim=-1)
        states,_=self.rnn(torch.cat([note,known],dim=-1));outputs=[head(states[:,-1]) for head in self.heads]
        offsets=torch.arange(255,device=x.device)[None,:]-127;actual=x[:,-1,0:1]+offsets
        outputs[0]=outputs[0].masked_fill((actual<0)|(actual>127),-1e9)
        return outputs

def conditioned_dataset(rows):
    base=dataset(rows);conditions=[]
    for row in rows:
        values=row['score_conditions'][-16:]
        if len(values)!=row['context_notes']:raise ValueError('上下文标注数量不符')
        conditions.append([UNKNOWN]*(16-len(values))+values)
    return (*base,torch.tensor(conditions,dtype=torch.long))

def mask_conditions(c,*,single_line=False,random_mask=False):
    c=c.clone()
    if single_line:c[:,:,4]=2;c[:,:,5]=4096
    if random_mask:
        shape=c.shape[:2]
        c[:,:,4].masked_fill_(torch.rand(shape,device=c.device)<.8,2)
        c[:,:,5].masked_fill_(torch.rand(shape,device=c.device)<.8,4096)
        c[:,:,0].masked_fill_(torch.rand(shape,device=c.device)<.2,0)
        missing=torch.rand(shape,device=c.device)<.05;c[:,:,2].masked_fill_(missing,0);c[:,:,3].masked_fill_(missing,385)
    return c
