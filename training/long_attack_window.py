"""Matched 64/128 attack windows; parameters and decoding policy unchanged."""
import math
from fractions import Fraction as Q
import torch
from torch import nn
from .past_duration_timeline import PastDurationTimelineModel
from .observed_meter import vector

def window_batch(histories,window):
    if window not in (64,128) or not histories or any(not h for h in histories):raise ValueError('Invalid window/history')
    lengths=torch.tensor([min(len(h),window) for h in histories]);width=int(lengths.max());pitch=torch.full((len(histories),width),128,dtype=torch.long);role=torch.full_like(pitch,6);timing=torch.zeros(len(histories),width,9)
    for i,history in enumerate(histories):
        selected=history[-window:];previous=None;ps=[];rs=[];ts=[]
        for j,e in enumerate(selected):
            p=e['pitch'];r=e['role'];onset=Q(e['onset_quarters'])
            if type(p) is not int or not 0<=p<=127 or r not in ('note_attack','grace_attack'):raise ValueError('Invalid attack')
            known=previous is not None and r=='note_attack' and previous['role']=='note_attack';delta=onset-Q(previous['onset_quarters']) if known else Q(0)
            if known and delta<=0:raise ValueError('Nonpositive observed interval')
            duration=e['known_duration_quarters'];duration_known=j<len(selected)-1 and duration is not None
            if duration_known and Q(duration)<=0:raise ValueError('Nonpositive known duration')
            ts.append([math.log1p(float(delta)),float(known)]+vector(e['meter'],e['bar_position_quarters'])+([math.log1p(float(Q(duration))),1.] if duration_known else [0.,0.]));ps.append(p);rs.append(int(r=='grace_attack'));previous=e
        n=len(selected);pitch[i,:n]=torch.tensor(ps);role[i,:n]=torch.tensor(rs);timing[i,:n]=torch.tensor(ts)
    return dict(schema='past_duration_timeline_v1',pitch=pitch,role=role,timing=timing,lengths=lengths)

class WindowAttackModel(PastDurationTimelineModel):
    def __init__(self,durations,waits,deltas,window):
        if window not in (64,128):raise ValueError('Invalid configured window')
        super().__init__(durations,waits,deltas);self.window=window
    def forward(self,b):
        if b.get('schema')!='past_duration_timeline_v1':raise ValueError('Unexpected schema')
        p,r,t,n=[b[k] for k in ('pitch','role','timing','lengths')]
        if p.shape!=r.shape or t.shape!=(*p.shape,9) or n.shape!=(len(p),):raise ValueError('Invalid input shapes')
        if not 1<=p.shape[1]<=self.window or (n<1).any() or (n>p.shape[1]).any() or not torch.isfinite(t).all():raise ValueError('Invalid visible window')
        x=torch.cat((self.pitch(p),self.role(r),t),-1);packed=nn.utils.rnn.pack_padded_sequence(x,n.cpu(),batch_first=True,enforce_sorted=False);_,hidden=self.rnn(packed)
        return [head(hidden[-1]) for head in self.heads]
