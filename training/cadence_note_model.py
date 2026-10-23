"""NC-SA research experiment: supervised cadence/phrase outputs, past-note inputs only."""
from torch import nn
from .temporal_note_model import TemporalNoteModel

class CadenceNoteModel(TemporalNoteModel):
    def __init__(self):
        super().__init__(True)
        self.annotation_heads=nn.ModuleList(nn.Linear(128,n) for n in (5,3))
    def forward(self,x,return_labels=False):
        outputs,hidden=super().forward(x,return_hidden=True)
        return (outputs,[head(hidden) for head in self.annotation_heads]) if return_labels else outputs
