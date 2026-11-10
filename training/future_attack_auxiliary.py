"""TRAIN-only multi-horizon pitch supervision; ordinary single-note inference."""
from collections import defaultdict
import torch
from torch import nn
from .register_written_attack import RegisterWrittenModel

HORIZONS=(2,4,8)
def targets(rows,train_ids):
    """Follow verified adjacent source-attack links inside TRAIN only."""
    links={}
    for i in train_ids:
        r=rows[i];key=(r['canonical_work'],r['source_line'],r['source_previous_event_index'])
        if key in links:raise ValueError('Duplicate source link')
        links[key]=i
    result={}
    for i in train_ids:
        start=rows[i];current=start;labels=[-100]*len(HORIZONS)
        for distance in range(2,max(HORIZONS)+1):
            key=(start['canonical_work'],start['source_line'],current['source_target_event_index'])
            if key not in links:break
            current=rows[links[key]]
            if current['split_group']!=start['split_group']:raise ValueError('Cross-group future')
            if distance in HORIZONS:labels[HORIZONS.index(distance)]=current['target']['pitch']-start['observed'][-1]['pitch']+127
        result[i]=labels
    return result

class FutureAttackModel(RegisterWrittenModel):
    def __init__(self,durations,waits):
        super().__init__(durations,waits)
        self.future=nn.ModuleList([nn.Linear(48,255) for _ in HORIZONS])
    def forward(self,x,lengths):
        embedded=torch.cat([self.pitch(x[:,:,0].long()),self.role(x[:,:,1].long()),x[:,:,2:3],x[:,:,3:8],x[:,:,8:9]],-1)
        packed=nn.utils.rnn.pack_padded_sequence(embedded,lengths.cpu(),batch_first=True,enforce_sorted=False)
        _,h=self.rnn(packed);self.last_hidden=h[-1]
        return [head(self.last_hidden) for head in self.heads]
    def future_logits(self,anchors):
        pitches=anchors[:,None]+torch.arange(255,device=anchors.device)[None,:]-127
        return [head(self.last_hidden).masked_fill((pitches<0)|(pitches>127),-1e9) for head in self.future]
    def inference_state(self):
        return {k:v for k,v in self.state_dict().items() if not k.startswith('future.')}
