"""Shared source/generated attack history, excluding notational tie segmentation."""
import copy,math
from fractions import Fraction as Q
import torch
from torch import nn
from .causal_tie_attacks import causal_tie_attacks
from .observed_meter import vector
from .attack_onset_delta import OnsetDeltaAttackModel,decode_onset_candidate

def source_timeline(events):
    contract=causal_tie_attacks(events)
    attacks=set(contract['attack_indices'])
    return [dict(pitch=e['pitch_midi'],role='grace_attack' if e['is_grace'] else 'note_attack',
                 onset_quarters=e['onset_quarters'],meter=copy.deepcopy(e['meter']),
                 bar_position_quarters=e['bar_position_quarters'])
            for i,e in enumerate(contract['trace']) if i in attacks]

def timeline_batch(histories):
    if not histories or any(not h for h in histories):raise ValueError('Empty attack history')
    lengths=torch.tensor([min(len(h),64) for h in histories]);width=int(lengths.max());pitch=torch.full((len(histories),width),128,dtype=torch.long);role=torch.full_like(pitch,6);timing=torch.zeros(len(histories),width,7)
    for row,history in enumerate(histories):
        # First cropped event has no known preceding interval, in both paths.
        previous=None
        for j,e in enumerate(history[-64:]):
            p=e['pitch'];r=e['role'];onset=Q(e['onset_quarters'])
            if type(p) is not int or not 0<=p<=127 or r not in ('note_attack','grace_attack'):raise ValueError('Invalid attack')
            known=previous is not None and r=='note_attack' and previous['role']=='note_attack'
            delta=onset-Q(previous['onset_quarters']) if known else Q(0)
            if known and delta<=0:raise ValueError('Nonpositive ordinary attack interval')
            pitch[row,j]=p;role[row,j]=int(r=='grace_attack')
            timing[row,j]=torch.tensor([math.log1p(float(delta)),float(known)]+vector(e['meter'],e['bar_position_quarters']))
            previous=e
    return dict(schema='attack_timeline_v1',pitch=pitch,role=role,timing=timing,lengths=lengths)

def append_generated(history,candidate):
    if not history or candidate['role']!='note_attack' or candidate['onset_quarters'] is None:raise ValueError('Unsupported generated timing')
    previous=history[-1];step=Q(candidate['onset_quarters'])-Q(previous['onset_quarters'])
    if step<=0:raise ValueError('Nonpositive generated interval')
    meter=previous['meter'];bar=Q(meter[0]*4,meter[1]);phase=(Q(previous['bar_position_quarters'])+step)%bar
    event=dict(pitch=candidate['pitch'],role='note_attack',onset_quarters=candidate['onset_quarters'],meter=copy.deepcopy(meter),bar_position_quarters=str(phase))
    return copy.deepcopy(history)+[event]

class TimelineAttackModel(OnsetDeltaAttackModel):
    def __init__(self,durations,waits,deltas):
        super().__init__(durations,waits,deltas);self.rnn=nn.GRU(31,48,batch_first=True)
    def forward(self,batch):
        if batch.get('schema')!='attack_timeline_v1':raise ValueError('Unexpected timeline schema')
        p,r,t,n=[batch[k] for k in ('pitch','role','timing','lengths')]
        if p.shape!=r.shape or t.shape!=(*p.shape,7) or n.shape!=(len(p),):raise ValueError('Invalid timeline shape')
        if not 1<=p.shape[1]<=64 or (n<1).any() or (n>p.shape[1]).any() or not torch.isfinite(t).all():raise ValueError('Invalid timeline lengths/timing')
        embedded=torch.cat((self.pitch(p),self.role(r),t),-1);packed=nn.utils.rnn.pack_padded_sequence(embedded,n.cpu(),batch_first=True,enforce_sorted=False);_,hidden=self.rnn(packed)
        return [h(hidden[-1]) for h in self.heads]

def timeline_rollout(model,history,durations,waits,deltas,steps=96):
    if not 1<=steps<=96:raise ValueError('Invalid research horizon')
    visible=copy.deepcopy(history);decisions=[];generated=[];model.eval()
    with torch.no_grad():
        for _ in range(steps):
            heads=model(timeline_batch([visible]))
            if len(heads)!=5 or any(not torch.isfinite(h).all() for h in heads):return dict(events=generated,decisions=decisions,stop='invalid_logits')
            classes=[int(h[0].argmax()) for h in heads];last=visible[-1]
            # Duration is absent from model inputs and ordinary placement uses
            # only onset delta. Pending state prevents consulting a fake end.
            state=dict(pitch=last['pitch'],is_grace=last['role']=='grace_attack',pending_tie=True,onset_quarters=last['onset_quarters'])
            record=dict(raw_classes=classes);decisions.append(record)
            try:candidate=decode_onset_candidate(classes,state,durations,waits,deltas)
            except ValueError as error:
                record['error']=str(error);return dict(events=generated,decisions=decisions,stop='invalid_raw_output')
            record['candidate']=candidate
            if candidate['onset_quarters'] is None:return dict(events=generated,decisions=decisions,stop='unsupported_grace_timing')
            if generated:
                gap=Q(candidate['onset_quarters'])-Q(generated[-1]['onset_quarters'])-Q(generated[-1]['notated_duration_quarters'])
                record['overlap']=gap<0;record['silence_head_disagrees']=gap!=Q(waits[classes[3]])
            visible=append_generated(visible,candidate);generated.append(candidate)
    return dict(events=generated,decisions=decisions,stop='horizon_completed')
