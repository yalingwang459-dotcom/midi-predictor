"""Past-note GRU; human-analysis auxiliary heads are outputs, never inputs."""
import torch
from torch import nn
from music21 import key, roman
from .interval_note_model import IntervalNoteModel

QUALITY = {'major':0,'minor':1,'diminished':2,'augmented':3}


def auxiliary_labels(rows):
    labels=[]
    for row in rows:
        target=row.get('auxiliary_target')
        if target is None:
            labels.append([-100]*4);continue
        tonic,mode=target['key'].rsplit(' ',1)
        k=key.Key(tonic,mode)
        chord=roman.RomanNumeral(target['roman'],k)
        labels.append([k.tonic.pitchClass,0 if k.mode=='major' else 1,
                       chord.root().pitchClass,QUALITY.get(chord.quality,4)])
    return torch.tensor(labels,dtype=torch.long)


class HarmonyNoteModel(IntervalNoteModel):
    def __init__(self):
        super().__init__()
        self.auxiliary_heads=nn.ModuleList(nn.Linear(128,n) for n in (12,2,12,5))

    def forward(self,x,return_auxiliary=False):
        combined=torch.cat([layer(x[:,:,i]) for i,layer in enumerate(
            (self.pitch,self.interval,self.duration,self.gap,self.velocity))],dim=-1)
        states,_=self.rnn(combined);hidden=states[:,-1]
        outputs=[head(hidden) for head in self.heads]
        actual=x[:,-1,0:1]+torch.arange(255,device=x.device)[None,:]-127
        outputs[0]=outputs[0].masked_fill((actual<0)|(actual>127),-1e9)
        if return_auxiliary:
            return outputs,[head(hidden) for head in self.auxiliary_heads]
        return outputs
