"""Map interval student scores to absolute pitches before train-only teacher KL."""
import torch
from torch.nn import functional as F


def absolute_pitch_logits(interval_logits,last_pitch):
    if interval_logits.ndim!=2 or interval_logits.shape[1]!=255 or last_pitch.shape!=(len(interval_logits),):raise ValueError('Bad interval/last-pitch shape')
    if ((last_pitch<0)|(last_pitch>127)).any():raise ValueError('Invalid observed MIDI pitch')
    indices=torch.arange(128,device=interval_logits.device)[None,:]-last_pitch[:,None]+127
    return interval_logits.gather(1,indices.long())


def teacher_kl(interval_logits,last_pitch,teacher_logits,temperature=2.):
    if temperature<=0 or teacher_logits.shape!=(len(interval_logits),128):raise ValueError('Invalid teacher distribution')
    student=absolute_pitch_logits(interval_logits,last_pitch).float()/temperature
    teacher=teacher_logits.detach().to(student.device).float()/temperature
    return F.kl_div(F.log_softmax(student,-1),F.softmax(teacher,-1),reduction='batchmean')*temperature**2
