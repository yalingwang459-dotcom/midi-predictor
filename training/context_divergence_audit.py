"""Read-only conditional-distribution/context diagnostics; never a decoder."""
import math
import torch
from .pitch_distribution_audit import describe

def interval_tail(features,k):
    values=[int(row[0])-127 for row in features if int(row[1]) in (0,1) and int(row[0])!=255]
    return tuple(values[-k:]) if len(values)>=k else None

def absolute_distribution(logits,anchor):
    if logits.shape!=(255,) or not 0<=anchor<=127:raise ValueError('Invalid relative pitch distribution')
    index=torch.arange(128,device=logits.device)-anchor+127
    return logits[index].softmax(-1)

def probability_js(p,q):
    if p.shape!=q.shape:raise ValueError('Different supports')
    m=(p+q)/2
    return float(.5*((p*(p.clamp_min(1e-30).log()-m.clamp_min(1e-30).log())).sum()+(q*(q.clamp_min(1e-30).log()-m.clamp_min(1e-30).log())).sum()))

def describe_forward(x,lengths,heads,support):
    if len(lengths)!=1:raise ValueError('Audit requires a single observed prefix')
    features=x[0,:int(lengths[0])].detach().cpu();anchor=round(float(features[-1,8])*127);logits=heads[0][0].detach().cpu().clone();pitches=torch.arange(255)+anchor-127;logits[(pitches<0)|(pitches>127)]=-1e9
    p=absolute_distribution(logits,anchor);result=dict(anchor=anchor,context_events=len(features),**describe(logits),mode_pitch=anchor+int(logits.argmax())-127,head_modes=[int(h[0].detach().argmax()) for h in heads],train_tail_counts={str(k):None if interval_tail(features,k) is None else support[k][interval_tail(features,k)] for k in [2,4,8]})
    return result,p

def summarize(records):
    if not records:return dict(n=0)
    return dict(n=len(records),repeat_mode_fraction=sum(r['mode_interval']==0 for r in records)/len(records),mean_repeat_probability=sum(r['zero_mass'] for r in records)/len(records),mean_mode_probability=sum(r['mode_probability'] for r in records)/len(records),mean_entropy_nats=sum(r['entropy_nats'] for r in records)/len(records),unseen_tail_fraction={str(k):sum(r['train_tail_counts'][str(k)]==0 for r in records if r['train_tail_counts'][str(k)] is not None)/max(1,sum(r['train_tail_counts'][str(k)] is not None for r in records)) for k in [2,4,8]})
