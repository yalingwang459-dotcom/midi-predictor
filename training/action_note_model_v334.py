"""Learned repeat/change factorization, with full 128-pitch marginal support."""
import torch
from torch import nn
from training.relative_note_model_v329 import RelativeNoteModel

class ActionNoteModel(RelativeNoteModel):
    def __init__(self,durations,waits):
        super().__init__(durations,waits,'relative')
        self.repeat=nn.Linear(128,1)
        nn.init.zeros_(self.repeat.weight)
        nn.init.zeros_(self.repeat.bias)

    def components(self,h,last_pitch):
        interval_scores=super().pitch_logits(h,last_pitch)
        # Change has 127 possible outcomes by definition; the repeat branch
        # restores the last pitch in the normalized full 128-pitch distribution.
        change_scores=interval_scores.scatter(1,last_pitch[:,None],-torch.inf)
        repeat_logit=self.repeat(h).squeeze(-1)
        return repeat_logit,change_scores

    def pitch_logits(self,h,last_pitch):
        repeat_logit,change=self.components(h,last_pitch)
        joint=torch.nn.functional.logsigmoid(-repeat_logit)[:,None]+change.log_softmax(-1)
        return joint.scatter(1,last_pitch[:,None],torch.nn.functional.logsigmoid(repeat_logit)[:,None])

    def greedy_pitch(self,h,last_pitch):
        repeat_logit,change=self.components(h,last_pitch)
        return torch.where(repeat_logit>=0,last_pitch,change.argmax(-1))
