"""Symmetric supervised next-pitch ranking loss; training only, no music rules."""
import math
import torch
from torch.nn import functional as F


def source_pitch_rank_loss(logits, targets, margin=0.5):
    if logits.ndim != 2 or logits.shape[1] < 2 or logits.shape[0] == 0:
        raise ValueError('Expected nonempty batch with at least two pitch classes')
    if targets.shape != (logits.shape[0],) or targets.dtype != torch.long:
        raise ValueError('Expected one int64 source target per context')
    if not math.isfinite(margin) or margin < 0 or not torch.isfinite(logits).all():
        raise ValueError('Invalid training scores or margin')
    if torch.any((targets < 0) | (targets >= logits.shape[1])):
        raise ValueError('Source target class out of bounds')
    correct = logits.gather(1, targets[:, None]).squeeze(1)
    wrong = logits.scatter(1, targets[:, None], float('-inf')).max(-1).values
    return F.softplus(margin + wrong - correct).mean()
