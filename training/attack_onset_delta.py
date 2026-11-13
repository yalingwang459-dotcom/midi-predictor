"""Separate next-attack onset label; never infer current tie ending from future."""
from fractions import Fraction as Q
import torch
from torch import nn
from torch.nn import functional as F
from .typed_attack_clock import ClockTypedAttackModel,decode_candidate
from .typed_attack_model import masked_attack_loss

def add_onset_labels(batch,rows,deltas):
    values=[Q(d) for d in deltas]
    if not values or len(set(values))!=len(values) or any(d<=0 for d in values):raise ValueError('Distinct positive onset intervals required')
    if len(rows)!=len(batch['lengths']):raise ValueError('Mismatched onset rows')
    lookup={d:i for i,d in enumerate(values)};labels=torch.zeros(len(rows),dtype=torch.long);mask=torch.zeros(len(rows),dtype=torch.bool)
    for i,row in enumerate(rows):
        timing=row['target_timing']
        if timing is not None:
            labels[i]=lookup[Q(timing['next_attack_onset_delta_quarters'])];mask[i]=True
    return dict(batch,onset_labels=labels,onset_mask=mask)

class OnsetDeltaAttackModel(ClockTypedAttackModel):
    def __init__(self,durations,waits,deltas):
        if deltas<1:raise ValueError('Onset vocabulary required')
        super().__init__(durations,waits);self.heads.append(nn.Linear(48,deltas))

def onset_attack_loss(logits,batch):
    if len(logits)!=5:raise ValueError('Five prediction heads required')
    valid=batch['onset_mask']
    if valid.dtype!=torch.bool or valid.shape!=(logits[4].shape[0],):raise ValueError('Invalid onset mask')
    onset=F.cross_entropy(logits[4][valid],batch['onset_labels'][valid]) if valid.any() else logits[4].sum()*0
    return masked_attack_loss(logits[:4],batch)+.3*onset

def decode_onset_candidate(classes,current,durations,waits,deltas):
    if len(classes)!=5:raise ValueError('Five output classes required')
    result=decode_candidate(classes[:4],current,durations,waits)
    delta=int(classes[4])
    if not 0<=delta<len(deltas):raise ValueError('Invalid onset class')
    step=Q(deltas[delta])
    if step<=0:raise ValueError('Nonpositive onset interval')
    if not current['is_grace'] and int(classes[1])==0:
        result['onset_quarters']=str(Q(current['onset_quarters'])+step)
        result['timing_status']='predicted_attack_onset_delta'
    # Silence and onset heads may disagree on generated histories; never repair.
    return result
