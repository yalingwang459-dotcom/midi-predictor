"""Small interface harness for v167 batches; not a deployed/trained replacement."""
import torch
from torch import nn
from torch.nn import functional as F
from .written_attack_model import WrittenAttackModel

class TypedAttackModel(WrittenAttackModel):
    def __init__(self,durations,waits):
        if durations<1 or waits<1:raise ValueError('Nonempty label vocabularies required')
        super().__init__(durations,waits)
        self.role=nn.Embedding(7,8)
        self.heads[0]=nn.Linear(48,255)

    def forward(self,batch):
        if batch.get('schema')!='research_written_attack_v1':raise ValueError('Unexpected batch schema')
        p,r,d,n=[batch[k] for k in ('pitch','role','log_written_duration','lengths')]
        if p.ndim!=2 or p.shape!=r.shape or p.shape!=d.shape or n.shape!=(p.shape[0],):raise ValueError('Invalid typed input shapes')
        if not 1<=p.shape[1]<=64 or (n<1).any() or (n>p.shape[1]).any():raise ValueError('Invalid visible lengths')
        x=torch.stack((p.to(d.dtype),r.to(d.dtype),d),dim=-1)
        return super().forward(x,n)

def masked_attack_loss(logits,batch):
    labels=batch['labels'];mask=batch['label_mask']
    if len(logits)!=4 or labels.shape!=mask.shape or labels.shape!=(logits[0].shape[0],4):raise ValueError('Invalid label masks')
    if mask.dtype!=torch.bool:raise ValueError('Boolean masks required')
    losses=[]
    for k,z in enumerate(logits):
        # Unknown targets never enter CE, even as arbitrary placeholder indices.
        valid=mask[:,k]
        term=F.cross_entropy(z[valid],labels[valid,k]) if valid.any() else z.sum()*0
        losses.append(term)
    return sum(w*term for w,term in zip((1.,.3,.3,.3),losses))
