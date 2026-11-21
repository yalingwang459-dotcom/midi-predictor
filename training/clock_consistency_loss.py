"""Probability mass of source-monophonic current-duration/gap/onset agreement, TRAIN only."""
import torch

def clock_consistency_loss(onset_logits,wait_logits,current_durations,onset_values,wait_values):
 if onset_logits.ndim!=2 or wait_logits.ndim!=2 or len(onset_logits)!=len(wait_logits) or current_durations.shape!=(len(onset_logits),):raise ValueError('Invalid clock batch')
 if onset_logits.shape[1]!=len(onset_values) or wait_logits.shape[1]!=len(wait_values):raise ValueError('Clock vocabulary shape mismatch')
 if (current_durations<=0).any():raise ValueError('Positive visible current durations required')
 delta=onset_logits.new_tensor(onset_values);wait=wait_logits.new_tensor(wait_values)
 if (delta<=0).any() or (wait<0).any():raise ValueError('Invalid clock vocabulary')
 compatible=(delta[None,:,None]-current_durations[:,None,None]-wait[None,None,:]).abs()<1e-6
 if not compatible.flatten(1).any(-1).all():raise ValueError('No compatible TRAINclock pair')
 mass=(onset_logits.softmax(-1)[:,:,None]*wait_logits.softmax(-1)[:,None,:]*compatible).sum((1,2))
 return -mass.clamp_min(1e-12).log().mean()
