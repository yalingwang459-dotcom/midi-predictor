"""Observed score clock and conservative single-candidate timing decoder."""
from fractions import Fraction as Q
import torch
from torch import nn
from torch.nn import functional as F
from .typed_attack_model import TypedAttackModel
from .observed_meter import vector

def observed_clock_batch(rows,trace):
    width=max(len(r['observed']) for r in rows);clock=torch.zeros(len(rows),width,5)
    for i,row in enumerate(rows):
        end=row['source_current_index']+1;start=end-len(row['observed'])
        if start<0:raise ValueError('Invalid visible clock range')
        for j,e in enumerate(trace[start:end]):
            clock[i,j]=torch.tensor(vector(e['meter'],e['bar_position_quarters']))
    return clock

class ClockTypedAttackModel(TypedAttackModel):
    def __init__(self,durations,waits):
        super().__init__(durations,waits)
        old=self.rnn.state_dict();self.rnn=nn.GRU(30,48,batch_first=True)
        old['weight_ih_l0']=F.pad(old['weight_ih_l0'],(0,5));self.rnn.load_state_dict(old)

    def forward(self,batch):
        if batch.get('schema')!='research_written_attack_v1':raise ValueError('Unexpected schema')
        p,r,d,n=[batch[k] for k in ('pitch','role','log_written_duration','lengths')];clock=batch['observed_clock']
        if p.ndim!=2 or p.shape!=r.shape or p.shape!=d.shape or n.shape!=(p.shape[0],) or clock.shape!=(*p.shape,5):raise ValueError('Invalid clock input shapes')
        if not 1<=p.shape[1]<=64 or (n<1).any() or (n>p.shape[1]).any() or not torch.isfinite(clock).all():raise ValueError('Invalid clock inputs')
        embedded=torch.cat((self.pitch(p),self.role(r),d[:,:,None],clock),-1)
        packed=nn.utils.rnn.pack_padded_sequence(embedded,n.cpu(),batch_first=True,enforce_sorted=False);_,hidden=self.rnn(packed)
        return [h(hidden[-1]) for h in self.heads]

def decode_candidate(classes,current,durations,waits):
    """Decode raw classes, never clamp, resample or infer an unseen tie ending."""
    interval,role,duration,wait=map(int,classes)
    if not 0<=interval<255 or role not in (0,1) or not 0<=duration<len(durations) or not 0<=wait<len(waits):raise ValueError('Invalid output class')
    pitch=current['pitch']+interval-127
    if not 0<=pitch<=127:raise ValueError('Raw output outside MIDI pitch range')
    d=Q(durations[duration]);w=Q(waits[wait])
    if d<=0 or w<0:raise ValueError('Invalid timing class')
    result=dict(pitch=pitch,role='grace_attack' if role else 'note_attack',notated_duration_quarters=str(d),onset_quarters=None)
    if role or current['is_grace']:result['timing_status']='unsupported_grace_timing'
    elif current['pending_tie']:result['timing_status']='current_tie_end_unobserved'
    else:
        result['onset_quarters']=str(Q(current['onset_quarters'])+Q(current['written_duration_quarters'])+w)
        result['timing_status']='ordinary_notated_timing'
    return result
