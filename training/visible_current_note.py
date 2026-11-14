"""Observed first-head duration/tie annotation, never future tied total duration."""
import copy,math
from fractions import Fraction as Q
import torch
from torch import nn
from torch.nn import functional as F
from .persistent_attack_memory import PersistentAttackModel,completed_features
from .past_duration_timeline import duration_history
from .causal_tie_attacks import causal_tie_attacks

def visible_history(events):
    history=duration_history(events);contract=causal_tie_attacks(events);ties={(Q(e['onset_quarters']),Q(e['grace_offset_quarters'])) for e in events if e['kind']=='tie'}
    for record,index in zip(history,contract['attack_indices']):
        e=contract['trace'][index];record['visible_local_duration_quarters']=e['duration_quarters'];record['visible_outgoing_tie']=(Q(e['onset_quarters']),Q(e['grace_offset_quarters'])) in ties
    return history

def visible_vector(event):
    d=Q(event['visible_local_duration_quarters'])
    if d<=0 or type(event['visible_outgoing_tie']) is not bool:raise ValueError('Invalid visible note metadata')
    return [math.log1p(float(d)),float(event['visible_outgoing_tie'])]

class VisibleCurrentModel(PersistentAttackModel):
    def __init__(self,durations,waits,deltas,enabled):
        super().__init__(durations,waits,deltas);self.rnn=nn.GRU(35,48,batch_first=True);self.enabled=enabled
    def embed(self,sequence):return F.pad(super().embed(sequence),(0,2))
    def forward(self,*args,**kwargs):raise ValueError('Use explicit visible-current queries or cache; legacy window batches are unsupported')
    def queries(self,sequence,indices,visible):
        ids=torch.as_tensor(indices,dtype=torch.long,device=sequence['pitch'].device)
        if ids.ndim!=1 or len(ids)==0 or (ids<0).any() or (ids>=len(sequence['pitch'])).any() or visible.shape!=(len(sequence['pitch']),2):raise ValueError('Invalid visible query')
        x=self.embed(sequence);maximum=int(ids.max())
        if maximum:
            states,_=self.rnn(x[:maximum][None,:,:]);before=states[0,(ids-1).clamp_min(0)];before=torch.where((ids>0)[:,None],before,torch.zeros_like(before))
        else:before=x.new_zeros(len(ids),48)
        current=x[ids].clone();current[:,31:33]=0
        if self.enabled:current[:,33:35]=visible[ids]
        _,query=self.rnn(current[:,None,:],before[None,:,:]);return [head(query[-1]) for head in self.heads]
    def cache_query(self,cache):
        current=cache['current'].clone();current[31:33]=0
        if self.enabled:current[33:35]=current.new_tensor(visible_vector(cache['event']))
        _,state=self.rnn(current[None,None,:],cache['before']);return [head(state[-1]) for head in self.heads]
    def cache_advance(self,cache,event,observed_previous_duration='UNCHANGED'):
        previous=cache['current'].clone()
        if observed_previous_duration!='UNCHANGED':
            d=observed_previous_duration
            if d is not None and Q(d)<=0:raise ValueError('Invalid observed duration')
            previous[31:33]=previous.new_tensor([math.log1p(float(Q(d))),1.] if d is not None else [0.,0.])
        previous[33:35]=0;_,before=self.rnn(previous[None,None,:],cache['before']);new=self.embed(completed_features([cache['event'],event]))[-1];result=dict(before=before,current=new,event=dict(event),count=cache['count']+1)
        return result,self.cache_query(result)

def expand_visible_parent(saved,model):
    result=copy.deepcopy(saved);key='rnn.weight_ih_l0';assert result['model'][key].shape==(144,33);result['model'][key]=F.pad(result['model'][key],(0,2));names=[name for name,_ in model.named_parameters()];pid=result['optimizer']['param_groups'][0]['params'][names.index(key)]
    for field in ('exp_avg','exp_avg_sq'):
        assert result['optimizer']['state'][pid][field].shape==(144,33);result['optimizer']['state'][pid][field]=F.pad(result['optimizer']['state'][pid][field],(0,2))
    return result
