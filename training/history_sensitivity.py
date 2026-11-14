"""Fixed-weight history ablations, never an output repair or training objective."""
import torch
from torch.nn.utils.rnn import pack_padded_sequence

def reset_history_queries(model,sequence,indices,history_length):
    """Reset before the last L events, preserving those events' observed vectors.

    The first retained inter-onset interval is deliberately NOT reset: this
    isolates earlier recurrent state and retains that one boundary observation.
    """
    ids=torch.as_tensor(indices,dtype=torch.long,device=sequence['pitch'].device)
    if history_length<1 or ids.ndim!=1 or len(ids)==0 or (ids<0).any() or (ids>=len(sequence['pitch'])).any():raise ValueError('Invalid history ablation')
    x=model.embed(sequence);lengths=(ids+1).clamp_max(history_length);width=int(lengths.max());starts=ids+1-lengths;positions=starts[:,None]+torch.arange(width,device=x.device)[None,:]
    selected=x[positions.clamp_max(len(x)-1)].clone();selected[torch.arange(len(ids),device=x.device),lengths-1,-2:]=0
    packed=pack_padded_sequence(selected,lengths.cpu(),batch_first=True,enforce_sorted=False);_,hidden=model.rnn(packed)
    return [head(hidden[-1]) for head in model.heads]

def embedded_past_gradient(model,sequence,index,pitch_class):
    if not 0<=index<len(sequence['pitch']) or not 0<=pitch_class<255:raise ValueError('Invalid diagnostic target')
    x=model.embed(sequence)[:index+1].detach().requires_grad_()
    before=model.rnn(x[:-1][None,:,:])[1] if index else x.new_zeros(1,1,48)
    current=x[-1].clone();current[-2:]=0;_,hidden=model.rnn(current[None,None,:],before);z=model.heads[0](hidden[-1]);objective=z.log_softmax(-1)[0,pitch_class]
    gradient=torch.autograd.grad(objective,x)[0]
    assert torch.count_nonzero(gradient[-1,-2:])==0
    norms=gradient.norm(dim=-1).detach();past=float(norms[:-1].sum())
    return dict(current_norm=float(norms[-1]),past_norm_sum=past,older_than={str(length):float(norms[:-length].sum())/past if past else None for length in (4,8,16,32,64,128)},scope='Local log-probability input sensitivity at fixed weights, not proof of musical importance or a global causal mechanism')
