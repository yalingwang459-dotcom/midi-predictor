"""Training-only uniform-class auxiliary batches; never resample validation/test."""
import torch


def class_pools(labels):
    if labels.ndim!=1 or ((labels!=-100)&((labels<0)|(labels>3))).any():
        raise ValueError('Expected four known classes or unknown -100')
    pools=[torch.where(labels==i)[0] for i in range(4)]
    if any(len(p)==0 for p in pools):raise ValueError('Missing training class')
    return pools


def balanced_indices(pools,per_class,generator):
    if per_class<1 or len(pools)!=4 or any(len(p)==0 for p in pools):raise ValueError('Invalid balanced batch')
    indices=torch.cat([p[torch.randint(len(p),(per_class,),generator=generator)] for p in pools])
    return indices[torch.randperm(len(indices),generator=generator)]
