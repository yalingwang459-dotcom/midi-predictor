"""Note-only prediction with optional observed beat features and <=64 past notes."""
import torch
from torch import nn
from .interval_note_model import IntervalNoteModel,unpack


def features(notes,timing,limit=64):
    if not 1<=limit<=64 or len(notes)!=len(timing):raise ValueError('Invalid context alignment')
    notes=notes[-limit:];timing=timing[-limit:];result=[]
    for i,(pos,_,pitch,duration,velocity) in enumerate(notes):
        previous=notes[i-1] if i else None
        result.append([pitch,127 if previous is None else pitch-previous[2]+127,
                       min(768,duration),0 if previous is None else min(768,max(0,pos-previous[0]-previous[3])),
                       min(15,velocity//8),*timing[i]])
    return result+[[0]*7]*(64-len(result))


def dataset(rows,limit):
    xs=[];ys=[];last=[];prior=[];ids=[]
    for r in rows:
        notes,target=unpack(r);timing=r['observed_timing']
        xs.append(features(notes,timing,limit))
        ys.append([target[2]-notes[-1][2]+127,max(0,target[0]-notes[-1][0]-notes[-1][3]),target[3],min(15,target[4]//8)])
        last.append(notes[-1][2]);prior.append(notes[-2][2] if len(notes)>1 else notes[-1][2]);ids.append(r['song_id'])
    return torch.tensor(xs),torch.tensor(ys),torch.tensor(last),torch.tensor(prior),ids


class TemporalNoteModel(IntervalNoteModel):
    def __init__(self,use_beat=True):
        super().__init__();self.use_beat=use_beat
        self.meter=nn.Embedding(65,8);self.phase=nn.Embedding(769,8)
        self.timing_projection=nn.Linear(16,80,bias=False)
        nn.init.zeros_(self.timing_projection.weight)

    def forward(self,x,return_hidden=False):
        embedded=torch.cat([layer(x[:,:,i]) for i,layer in enumerate(
            (self.pitch,self.interval,self.duration,self.gap,self.velocity))],dim=-1)
        if self.use_beat:
            embedded=embedded+self.timing_projection(torch.cat((self.meter(x[:,:,5]),self.phase(x[:,:,6])),dim=-1))
        lengths=(x[:,:,2]>0).sum(-1)
        if (lengths==0).any():raise ValueError('Empty context')
        packed=nn.utils.rnn.pack_padded_sequence(embedded,lengths.cpu(),batch_first=True,enforce_sorted=False)
        _,hidden=self.rnn(packed);outputs=[head(hidden[-1]) for head in self.heads]
        pitch=x[torch.arange(len(x),device=x.device),lengths-1,0:1]
        actual=pitch+torch.arange(255,device=x.device)[None,:]-127
        outputs[0]=outputs[0].masked_fill((actual<0)|(actual>127),-1e9)
        return (outputs,hidden[-1]) if return_hidden else outputs
