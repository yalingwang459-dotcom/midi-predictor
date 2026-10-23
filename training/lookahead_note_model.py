"""Self-supervised future pitch targets; inference still returns one note only."""
import torch
from torch import nn
from .temporal_note_model import TemporalNoteModel


def future_labels(rows):
    successors={}
    for r in rows:
        key=(r['song_id'],r['source_context_onsets'][-1])
        if key in successors:raise ValueError('Ambiguous performed-note successor')
        successors[key]=r
    labels=[]
    for r in rows:
        current=r;target=[];base=r['previous_pitch']
        for _ in range(3):
            nxt=None if current is None else successors.get((r['song_id'],current['source_target_start']))
            if nxt is not None and nxt['previous_pitch']!=current['target_pitch']:
                raise ValueError('Source pitch continuity mismatch')
            target.append(-100 if nxt is None else nxt['target_pitch']-base+127)
            current=nxt
        labels.append(target)
    return torch.tensor(labels,dtype=torch.long)


class LookaheadNoteModel(TemporalNoteModel):
    def __init__(self):
        super().__init__(True)
        self.future_heads=nn.ModuleList(nn.Linear(128,255) for _ in range(3))

    def forward(self,x,return_future=False):
        outputs,hidden=super().forward(x,return_hidden=True)
        return (outputs,[head(hidden) for head in self.future_heads]) if return_future else outputs
