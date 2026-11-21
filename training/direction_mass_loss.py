"""True-source direction-group probability loss, no group-first decoder."""
import torch
from torch.nn import functional as F

def direction_mass_loss(logits,labels,mask):
 if logits.ndim!=2 or logits.shape[1]!=255 or labels.shape!=(len(logits),) or mask.shape!=labels.shape or mask.dtype!=torch.bool:raise ValueError('Invalid direction-group batch')
 if not mask.any():return logits.sum()*0
 z=logits[mask];target=labels[mask]
 if (target<0).any() or (target>=255).any():raise ValueError('Invalid true-source interval class')
 group_logits=torch.stack((torch.logsumexp(z[:,:127],-1),z[:,127],torch.logsumexp(z[:,128:],-1)),-1)
 return F.cross_entropy(group_logits,torch.sign(target-127)+1)
