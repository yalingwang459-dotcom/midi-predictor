"""Normalized training-only trajectory margin; no runtime music rules."""
import torch
from torch.nn import functional as F

def margin_loss(positive,negative,steps,reference_positive=None,reference_negative=None):
    if positive.ndim!=1 or negative.shape!=positive.shape or not isinstance(steps,int) or steps<=0:
        raise ValueError('Invalid trajectory scores')
    if (reference_positive is None)!=(reference_negative is None):
        raise ValueError('Incomplete reference')
    margin=positive-negative
    if reference_positive is not None:
        if reference_positive.shape!=positive.shape or reference_negative.shape!=positive.shape:
            raise ValueError('Reference shape mismatch')
        margin=margin-(reference_positive-reference_negative)
    return -F.logsigmoid(margin/steps).mean()
