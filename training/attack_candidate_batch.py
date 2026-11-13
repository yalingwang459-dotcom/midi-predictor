"""Explicit research batch schema, separate from the legacy nine-feature loader."""
import math
from fractions import Fraction as Q
import torch

ROLES={'note_attack':0,'grace_attack':1,'tie_continuation':2,'written_rest':3,'written_skip':4,'written_multirest':5}

def candidate_batch(rows,durations,waits):
    if not rows:raise ValueError('Empty candidate batch')
    if len(set(map(Q,durations)))!=len(durations) or len(set(map(Q,waits)))!=len(waits):raise ValueError('Duplicate timing vocabulary')
    if any(Q(d)<=0 for d in durations) or any(Q(w)<0 for w in waits):raise ValueError('Invalid timing vocabulary')
    dv={str(Q(d)):i for i,d in enumerate(durations)};wv={str(Q(w)):i for i,w in enumerate(waits)}
    lengths=torch.tensor([len(r['observed']) for r in rows]);width=int(lengths.max())
    pitch=torch.full((len(rows),width),128,dtype=torch.long);role=torch.full((len(rows),width),6,dtype=torch.long);duration=torch.zeros(len(rows),width)
    labels=torch.zeros(len(rows),4,dtype=torch.long);mask=torch.ones(len(rows),4,dtype=torch.bool)
    for i,row in enumerate(rows):
        observed=row['observed']
        if not observed or len(observed)>64 or observed[-1]['role'] not in ('note_attack','grace_attack'):raise ValueError('Input must end at observed attack, maximum64events')
        for j,t in enumerate(observed):
            r=ROLES[t['role']];p=t['pitch'];d=Q(t['written_duration_quarters'])
            if d<=0:raise ValueError('Nonpositive observed duration')
            if (r<=2 and (type(p) is not int or not 0<=p<=127)) or (r>2 and p is not None):raise ValueError('Pitch/role mismatch')
            pitch[i,j]=128 if p is None else p;role[i,j]=r;duration[i,j]=math.log2(float(d))
        t=row['target'];p=t['pitch']
        if type(p) is not int or not 0<=p<=127:raise ValueError('Invalid target pitch')
        if t['role'] not in ('note_attack','grace_attack'):raise ValueError('Target must be one new attack')
        labels[i,0]=p-observed[-1]['pitch']+127;labels[i,1]=int(t['role']=='grace_attack')
        d=t['notated_total_tied_duration_quarters'];timing=row['target_timing']
        if d is None:mask[i,2]=False
        else:labels[i,2]=dv[str(Q(d))]
        if timing is None:mask[i,3]=False
        else:labels[i,3]=wv[str(Q(timing['intervening_notated_silence_quarters']))]
    return dict(pitch=pitch,role=role,log_written_duration=duration,lengths=lengths,labels=labels,label_mask=mask,
                schema='research_written_attack_v1',training_admitted=False)
