"""Symmetric true-source pitch ranking across direction groups, TRAIN only."""
import torch
from torch.nn import functional as F

def direction_margin_loss(logits,labels,mask,margin=.5):
 if logits.ndim!=2 or logits.shape[1]!=255 or labels.shape!=(len(logits),) or mask.shape!=labels.shape or mask.dtype!=torch.bool:raise ValueError('Invalid pitch ranking batch')
 if margin<0:raise ValueError('Nonnegative margin required')
 if not mask.any():return logits.sum()*0
 z=logits[mask];truth=labels[mask]
 if (truth<0).any() or(truth>=255).any():raise ValueError('Invalid relative pitch target')
 directions=torch.sign(torch.arange(255,device=z.device)-127);actual=directions[truth];wrong=directions[None]!=actual[:,None];negative=z.masked_fill(~wrong,float('-inf')).max(-1).values;positive=z.gather(1,truth[:,None]).squeeze(1)
 return F.relu(margin+negative-positive).mean()
