"""Training-only uniform chromatic transposition; original interval targets unchanged."""
import torch

def transpose_batch(x,anchors,offsets):
    if x.ndim!=3 or x.shape[2]!=9 or len(anchors)!=len(x) or len(offsets)!=len(x):raise ValueError('Invalid batch shape')
    shifts=torch.as_tensor(offsets,dtype=x.dtype,device=x.device)
    if not torch.equal(shifts,shifts.round()):raise ValueError('Offsets must be integer semitones')
    observed=x[:,:,1]<2
    register=x[:,:,8]*127+shifts[:,None]
    if torch.any((register[observed]<-1e-4)|(register[observed]>127.0001)):raise ValueError('Observed transposition outside MIDI')
    moved_anchors=anchors+shifts.to(anchors.dtype)
    if torch.any((moved_anchors<0)|(moved_anchors>127)):raise ValueError('Anchor outside MIDI')
    result=x.clone();result[:,:,8]=torch.where(observed,register/127,x[:,:,8])
    return result,moved_anchors
