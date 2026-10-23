"""NC-SA personal experiment: learn marker-distance as an auxiliary output only."""
from torch import nn
from .temporal_note_model import TemporalNoteModel

class PhraseDistanceModel(TemporalNoteModel):
    def __init__(self):
        super().__init__(True)
        self.annotation_heads=nn.ModuleList([nn.Linear(128,4)])
    def forward(self,x,return_labels=False):
        outputs,hidden=super().forward(x,return_hidden=True)
        return (outputs,[head(hidden) for head in self.annotation_heads]) if return_labels else outputs
