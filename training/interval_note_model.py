"""Compact learned single-note baseline: note features -> one next-note event.
No repetition penalty, scale mask, direction rule, sampling or phrase generation.
"""
import torch
from torch import nn
from .tokenizer import TOKENS, decode_event

CONTEXT=16

def unpack(row):
    end=row['target_start']-1
    notes=[decode_event(row['tokens'][i:i+5]) for i in range(end-row['context_notes']*5,end,5)]
    target=decode_event(row['tokens'][row['target_start']:-1])
    return notes,target

def features(notes):
    """Only observed events; target onset/duration never enter the input."""
    x=[]
    for i,(pos,track,pitch,duration,velocity) in enumerate(notes[-CONTEXT:]):
        previous=notes[-CONTEXT:][i-1] if i else None
        interval=127 if previous is None else pitch-previous[2]+127
        gap=0 if previous is None else max(0,pos-previous[0]-previous[3])
        x.append([pitch,interval,min(768,duration),min(768,gap),min(15,velocity//8)])
    return [[0,0,0,0,0]]*(CONTEXT-len(x))+x

class IntervalNoteModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.pitch=nn.Embedding(128,24);self.interval=nn.Embedding(255,24)
        self.duration=nn.Embedding(769,12);self.gap=nn.Embedding(769,12);self.velocity=nn.Embedding(16,8)
        self.rnn=nn.GRU(80,128,num_layers=2,batch_first=True,dropout=.1)
        self.heads=nn.ModuleList([nn.Linear(128,n) for n in (255,769,769,16)])
    def forward(self,x):
        combined=torch.cat([layer(x[:,:,i]) for i,layer in enumerate((self.pitch,self.interval,self.duration,self.gap,self.velocity))],dim=-1)
        states,_=self.rnn(combined)
        h=states[:,-1]
        outputs=[head(h) for head in self.heads]
        # MIDI validity only. Never mask musical repetitions or directions.
        offsets=torch.arange(255,device=x.device)[None,:]-127
        actual=x[:,-1,0:1]+offsets
        outputs[0]=outputs[0].masked_fill((actual<0)|(actual>127),-1e9)
        return outputs

def dataset(rows):
    inputs=[];labels=[];last=[];previous=[];ids=[]
    for row in rows:
        notes,target=unpack(row);end=notes[-1][0]+notes[-1][3]
        inputs.append(features(notes));labels.append([target[2]-notes[-1][2]+127,max(0,target[0]-end),target[3],min(15,target[4]//8)])
        last.append(notes[-1][2]);previous.append(notes[-2][2] if len(notes)>1 else notes[-1][2]);ids.append(row['song_id'])
    return torch.tensor(inputs),torch.tensor(labels),torch.tensor(last),torch.tensor(previous),ids
