"""Stratified END classification with a declared empirical class mass."""
import torch
from torch.nn import functional as F

def terminal_loss(continue_logits,end_logits,end_mass):
    if not 0 < end_mass < 1:raise ValueError('END mass must be strictly between zero and one')
    if continue_logits.ndim!=2 or end_logits.ndim!=2 or continue_logits.shape[1]!=2 or end_logits.shape[1]!=2 or len(continue_logits)==0 or len(end_logits)==0:raise ValueError('Nonempty binary logit groups required')
    negative=F.cross_entropy(continue_logits,torch.zeros(len(continue_logits),dtype=torch.long,device=continue_logits.device))
    positive=F.cross_entropy(end_logits,torch.ones(len(end_logits),dtype=torch.long,device=end_logits.device))
    return (1-end_mass)*negative+end_mass*positive,negative,positive
