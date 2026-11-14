"""Causal GRU queries with completed past state and a masked current attack."""
import math
from fractions import Fraction as Q
import torch
from .long_attack_window import WindowAttackModel
from .observed_meter import vector

def completed_features(history):
    if not history:raise ValueError('Empty observed history')
    ps=[];rs=[];ts=[];previous=None
    for e in history:
        p=e['pitch'];r=e['role'];known=previous is not None and r==previous['role']=='note_attack'
        if type(p) is not int or not 0<=p<=127 or r not in ('note_attack','grace_attack'):raise ValueError('Invalid attack')
        delta=Q(e['onset_quarters'])-Q(previous['onset_quarters']) if known else Q(0)
        if known and delta<=0:raise ValueError('Nonpositive attack interval')
        d=e['known_duration_quarters']
        if d is not None and Q(d)<=0:raise ValueError('Invalid known duration')
        ps.append(p);rs.append(int(r=='grace_attack'));ts.append([math.log1p(float(delta)),float(known)]+vector(e['meter'],e['bar_position_quarters'])+([math.log1p(float(Q(d))),1.] if d is not None else [0.,0.]));previous=e
    return dict(pitch=torch.tensor(ps),role=torch.tensor(rs),timing=torch.tensor(ts))

class PersistentAttackModel(WindowAttackModel):
    def __init__(self,durations,waits,deltas):super().__init__(durations,waits,deltas,128)
    def embed(self,sequence):
        return torch.cat((self.pitch(sequence['pitch']),self.role(sequence['role']),sequence['timing']),-1)
    def queries(self,sequence,indices):
        """Completed state before i may see only <i; current i is separate/masked.

        Complete-duration values at i or later cannot affect query i, even when
        a whole source tensor is supplied. No bidirectional recurrence.
        """
        ids=torch.as_tensor(indices,dtype=torch.long,device=sequence['pitch'].device)
        if ids.ndim!=1 or len(ids)==0 or (ids<0).any() or (ids>=len(sequence['pitch'])).any():raise ValueError('Invalid query indices')
        x=self.embed(sequence);maximum=int(ids.max())
        if maximum:
            states,_=self.rnn(x[:maximum][None,:,:]);before=states[0,(ids-1).clamp_min(0)];before=torch.where((ids>0)[:,None],before,torch.zeros_like(before))
        else:before=x.new_zeros(len(ids),48)
        current=x[ids].clone();current[:,-2:]=0
        _,query=self.rnn(current[:,None,:],before[None,:,:])
        return [head(query[-1]) for head in self.heads]
    def cache_init(self,history):
        sequence=completed_features(history);x=self.embed(sequence)
        before=self.rnn(x[:-1][None,:,:])[1] if len(history)>1 else x.new_zeros(1,1,48)
        cache=dict(before=before,current=x[-1].clone(),event=dict(history[-1]),count=len(history))
        return cache,self.cache_query(cache)
    def cache_query(self,cache):
        current=cache['current'].clone();current[-2:]=0
        _,state=self.rnn(current[None,None,:],cache['before'])
        return [head(state[-1]) for head in self.heads]
    def cache_advance(self,cache,event,observed_previous_duration='UNCHANGED'):
        previous=cache['current'].clone()
        if observed_previous_duration!='UNCHANGED':
            d=observed_previous_duration
            if d is not None and Q(d)<=0:raise ValueError('Invalid observed duration update')
            previous[-2:]=previous.new_tensor([math.log1p(float(Q(d))),1.] if d is not None else [0.,0.])
        _,before=self.rnn(previous[None,None,:],cache['before'])
        new=self.embed(completed_features([cache['event'],event]))[-1]
        result=dict(before=before,current=new,event=dict(event),count=cache['count']+1)
        return result,self.cache_query(result)
