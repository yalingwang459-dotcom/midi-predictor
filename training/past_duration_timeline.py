"""Causally available past durations with an explicitly hidden current duration."""
import copy,math
from fractions import Fraction as Q
import torch
from torch import nn
from torch.nn import functional as F
from .attack_timeline import timeline_batch,source_timeline,TimelineAttackModel,append_generated
from .causal_tie_attacks import causal_tie_attacks

def duration_history(events):
    contract=causal_tie_attacks(events);history=source_timeline(events);trace=contract['trace'];continuations=set(contract['continuation_indices'])
    ties={(Q(e['onset_quarters']),Q(e['grace_offset_quarters'])) for e in events if e['kind']=='tie'}
    for record,index in zip(history,contract['attack_indices']):
        chain=[index];j=index+1
        while j in continuations:chain.append(j);j+=1
        last=trace[chain[-1]];pending=(Q(last['onset_quarters']),Q(last['grace_offset_quarters'])) in ties
        record['known_duration_quarters']=None if pending else str(sum((Q(trace[k]['duration_quarters']) for k in chain),Q(0)))
    return history

def duration_batch(histories,enabled=True):
    b=timeline_batch(histories);extra=torch.zeros(len(histories),b['pitch'].shape[1],2)
    for i,history in enumerate(histories):
        selected=history[-64:]
        for j,event in enumerate(selected[:-1]):
            value=event['known_duration_quarters']
            if enabled and value is not None:
                d=Q(value)
                if d<=0:raise ValueError('Invalid past duration')
                extra[i,j]=torch.tensor([math.log1p(float(d)),1.])
        # Last/current attack duration is always hidden, even when caller knows it.
    b['timing']=torch.cat((b['timing'],extra),-1);b['schema']='past_duration_timeline_v1';return b

def append_duration_generated(history,candidate):
    out=append_generated(history,candidate)
    out[-1]['known_duration_quarters']=candidate['notated_duration_quarters']
    # Previously unknown seed durations remain unknown: no source lookahead.
    return out

class PastDurationTimelineModel(TimelineAttackModel):
    def __init__(self,durations,waits,deltas):
        super().__init__(durations,waits,deltas);self.rnn=nn.GRU(33,48,batch_first=True)
    def forward(self,b):
        if b.get('schema')!='past_duration_timeline_v1':raise ValueError('Unexpected past-duration schema')
        p,r,t,n=[b[k] for k in ('pitch','role','timing','lengths')]
        if p.shape!=r.shape or t.shape!=(*p.shape,9) or n.shape!=(len(p),):raise ValueError('Invalid past-duration input')
        if not 1<=p.shape[1]<=64 or (n<1).any() or (n>p.shape[1]).any() or not torch.isfinite(t).all():raise ValueError('Invalid visible window')
        x=torch.cat((self.pitch(p),self.role(r),t),-1);packed=nn.utils.rnn.pack_padded_sequence(x,n.cpu(),batch_first=True,enforce_sorted=False);_,hidden=self.rnn(packed)
        return [head(hidden[-1]) for head in self.heads]

def expanded_parent(saved,model):
    result=copy.deepcopy(saved);key='rnn.weight_ih_l0';assert result['model'][key].shape==(144,31)
    result['model'][key]=F.pad(result['model'][key],(0,2))
    names=[name for name,_ in model.named_parameters()];ids=result['optimizer']['param_groups'][0]['params'];pid=ids[names.index(key)]
    for name in ('exp_avg','exp_avg_sq'):
        assert result['optimizer']['state'][pid][name].shape==(144,31)
        result['optimizer']['state'][pid][name]=F.pad(result['optimizer']['state'][pid][name],(0,2))
    return result
