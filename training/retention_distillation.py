"""Frozen-parent pitch distributions on training-only rehearsal examples."""
import torch
from .pitch_distillation import absolute_pitch_logits,teacher_kl


def classical_pools(rows):
    pools={d:torch.tensor([i for i,r in enumerate(rows) if r['domain']==d],dtype=torch.long) for d in ('classical_piano','classical_quartet')}
    if any(len(v)==0 for v in pools.values()):raise ValueError('Missing classical rehearsal domain')
    return pools


def rehearsal_batch(pools,generator,per_domain=24):
    return torch.cat([p[torch.randint(len(p),(per_domain,),generator=generator)] for p in pools.values()])


def cache_parent(parent,x,last,batch_size=256):
    parent.eval();result=[]
    with torch.inference_mode():
        for i in range(0,len(x),batch_size):result.append(absolute_pitch_logits(parent(x[i:i+batch_size])[0],last[i:i+batch_size]).detach().clone())
    return torch.cat(result).detach()


def retention_loss(interval_logits,last,parent_logits):
    return teacher_kl(interval_logits,last,parent_logits,temperature=2.)
