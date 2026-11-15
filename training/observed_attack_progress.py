"""Observed attack index as a query-only cue, without phrase/end/repeat labels."""
import copy,math
import torch
from torch import nn
from torch.nn import functional as F
from .visible_current_note import VisibleCurrentModel,visible_vector

class ObservedProgressModel(VisibleCurrentModel):
    def __init__(self,durations,waits,deltas,progress_enabled):
        super().__init__(durations,waits,deltas,True)
        self.rnn=nn.GRU(36,48,batch_first=True);self.progress_enabled=progress_enabled
    def embed(self,sequence):return F.pad(super().embed(sequence),(0,1))
    def queries(self,sequence,indices,visible):
        ids=torch.as_tensor(indices,dtype=torch.long,device=sequence['pitch'].device)
        if ids.ndim!=1 or len(ids)==0 or (ids<0).any() or (ids>=len(sequence['pitch'])).any() or visible.shape!=(len(sequence['pitch']),2):raise ValueError('Invalid progress query')
        x=self.embed(sequence);maximum=int(ids.max())
        if maximum:
            states,_=self.rnn(x[:maximum][None,:,:]);before=states[0,(ids-1).clamp_min(0)];before=torch.where((ids>0)[:,None],before,torch.zeros_like(before))
        else:before=x.new_zeros(len(ids),48)
        current=x[ids].clone();current[:,31:33]=0;current[:,33:35]=visible[ids]
        if self.progress_enabled:current[:,35]=torch.log1p(ids.to(dtype=x.dtype))
        _,state=self.rnn(current[:,None,:],before[None,:,:]);return [head(state[-1]) for head in self.heads]
    def cache_query(self,cache):
        if type(cache['count']) is not int or cache['count']<1:raise ValueError('Positive observed attack count required')
        current=cache['current'].clone();current[31:33]=0;current[33:35]=current.new_tensor(visible_vector(cache['event']));current[35]=math.log(cache['count']) if self.progress_enabled else 0.
        _,state=self.rnn(current[None,None,:],cache['before']);return [head(state[-1]) for head in self.heads]

def expand_progress_parent(saved,model):
    result=copy.deepcopy(saved);key='rnn.weight_ih_l0';assert result['model'][key].shape==(144,35)
    result['model'][key]=F.pad(result['model'][key],(0,1));names=[name for name,_ in model.named_parameters()];pid=result['optimizer']['param_groups'][0]['params'][names.index(key)]
    for field in ('exp_avg','exp_avg_sq'):
        assert result['optimizer']['state'][pid][field].shape==(144,35);result['optimizer']['state'][pid][field]=F.pad(result['optimizer']['state'][pid][field],(0,1))
    return result
