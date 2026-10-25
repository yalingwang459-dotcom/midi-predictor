"""Rejected research baseline; one-note contrast in learned state space. Single-thread use only."""
import torch
from torch.nn import functional as F
from .temporal_note_model import features
from .pitch_distillation import absolute_pitch_logits


def scored_states(model,x):
    captured=[]
    def capture(module,args,result):captured.append(result[0])
    handle=model.rnn.register_forward_hook(capture)
    try:outputs=model(x)
    finally:handle.remove()
    if len(captured)!=1:raise ValueError('Expected one recurrent pass')
    states,lengths=torch.nn.utils.rnn.pad_packed_sequence(captured[0],batch_first=True,total_length=64)
    return outputs,states,lengths


def select_note(model,notes,timing,alpha=.6,top_k=5):
    if not 0<=alpha<=1 or not 1<=top_k<=128:raise ValueError('Invalid contrastive parameters')
    if model.training:raise ValueError('Decoder requires eval mode')
    with torch.inference_mode():
        x=torch.tensor([features(notes,timing,64)]);out,states,lengths=scored_states(model,x)
        logits=absolute_pitch_logits(out[0],torch.tensor([notes[-1][2]]))[0];probs=logits.softmax(-1);top=probs.topk(top_k)
        gap=int(out[1][0,:49].argmax());duration=1+int(out[2][0,1:97].argmax());velocity=min(127,int(out[3].argmax())*8+4)
        onset=notes[-1][0]+notes[-1][3]+gap;mid,phase=timing[-1];n=(mid-1)//4+1;d=(2,4,8,16)[(mid-1)%4];next_time=[mid,(phase+notes[-1][3]+gap)%(n*96//d)]
        candidates=[(onset,0,int(p),duration,velocity) for p in top.indices]
        cx=torch.tensor([features([*notes,note],[*timing,next_time],64) for note in candidates]);_,future,fl=scored_states(model,cx)
        future=F.normalize(future[torch.arange(len(candidates)),fl-1],dim=-1);past=F.normalize(states[0,:int(lengths[0])],dim=-1)
        similarity=(future@past.T).max(-1).values;scores=(1-alpha)*top.values-alpha*similarity;chosen=int(scores.argmax())
        proof=dict(alpha=alpha,top_k=top_k,raw_best_pitch=int(top.indices[0]),selected_pitch=candidates[chosen][2],
                   candidates=[dict(pitch=int(p),raw_probability=float(prob),max_state_similarity=float(sim),score=float(score)) for p,prob,sim,score in zip(top.indices,top.values,similarity,scores)],
                   scope='Deterministic model-state contrast,not trained weights,calibrated probabilities or composition rules; top-k shortlist, no pitch-specific blacklist or repetition cap')
        return candidates[chosen],next_time,proof
