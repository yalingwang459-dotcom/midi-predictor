"""Relative source conditioning on genuine paired exit/continue histories."""
import torch
from torch.nn import functional as F

def source_prefix_contrast(logits):
 if logits.ndim!=2 or logits.shape[1]!=255 or not len(logits) or len(logits)%2:raise ValueError('Alternating exit/continue rows of255pitch logits required')
 other=torch.cat((logits[:,:127],logits[:,128:]),dim=1)
 odds=logits[:,127]-torch.logsumexp(other,dim=1)
 pairs=odds.reshape(-1,2)
 return F.softplus(pairs[:,0]-pairs[:,1]).mean()
