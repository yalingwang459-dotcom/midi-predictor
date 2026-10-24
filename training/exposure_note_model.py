"""Personal research: redundant behavior supervision and pitch-only self-fed contexts."""
import torch
from torch import nn
from .phrase_distance_model import PhraseDistanceModel
from .temporal_note_model import TemporalNoteModel

class ExposureNoteModel(PhraseDistanceModel):
    def __init__(self):
        super().__init__()
        self.behavior_heads=nn.ModuleList(nn.Linear(128,n) for n in (2,4,4))
    def forward(self,x,return_behavior=False):
        output,hidden=TemporalNoteModel.forward(self,x,return_hidden=True)
        return (output,[head(hidden) for head in self.behavior_heads]) if return_behavior else output


def behavior_labels(x,y):
    lengths=(x[:,:,2]>0).sum(-1);idx=torch.arange(len(x));last=x[idx,lengths-1]
    delta=y[:,0]-127;previous=last[:,1]-127
    direction=torch.full_like(delta,3) # no prior direction
    direction[delta==0]=0
    direction[(delta!=0)&(delta*previous>0)]=1
    direction[(delta!=0)&(delta*previous<0)]=2
    rhythm=(y[:,2]!=last[:,2]).long()+2*(y[:,1]!=last[:,3]).long()
    return torch.stack(((delta==0).long(),direction,rhythm),-1)


def self_feed_pitch(model,x,y,probability,generator):
    if not 0<=probability<=1:raise ValueError('Invalid exposure probability')
    augmented=x.clone();targets=y.clone();lengths=(x[:,:,2]>0).sum(-1)
    if probability==0:return augmented,targets,dict(attempted=0,changed=0)
    chosen=torch.where((torch.rand(len(x),generator=generator)<probability)&(lengths>=2))[0]
    if len(chosen)==0:return augmented,targets,dict(attempted=0,changed=0)
    end=lengths[chosen]-1;prefix=x[chosen].clone();prefix[torch.arange(len(chosen)),end]=0
    was_training=model.training
    try:
        model.eval()
        with torch.no_grad():interval=model(prefix)[0].argmax(-1)-127
    finally:model.train(was_training)
    previous=x[chosen,end-1,0];suggestion=previous+interval
    original=x[chosen,end,0];actual_target=original+y[chosen,0]-127
    augmented[chosen,end,0]=suggestion
    augmented[chosen,end,1]=suggestion-previous+127
    targets[chosen,0]=actual_target-suggestion+127
    return augmented,targets,dict(attempted=len(chosen),changed=int((suggestion!=original).sum()))
