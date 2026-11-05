"""Frozen-distribution diagnostic only; no logits modification or learned fix."""
import torch

def choose(logits,generator=None):
 if generator is None:return int(logits.argmax())
 if torch.isnan(logits).any() or torch.isposinf(logits).any() or not torch.isfinite(logits).any():raise ValueError('Invalid categorical logits')
 return int(torch.multinomial(torch.softmax(logits,dim=-1),1,generator=generator))

def event_choices(outputs,policy,generator):
 if policy not in ('greedy','pitch_sample','event_sample'):raise ValueError('Unknown diagnostic policy')
 stochastic_pitch=policy!='greedy';stochastic_other=policy=='event_sample'
 return (choose(outputs[0][0],generator if stochastic_pitch else None),choose(outputs[1][0,:49],generator if stochastic_other else None),1+choose(outputs[2][0,1:97],generator if stochastic_other else None),min(127,choose(outputs[3][0],generator if stochastic_other else None)*8+4))
