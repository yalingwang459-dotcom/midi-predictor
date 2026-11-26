"""Stable widening. Explicit sorted names, independent of safetensors map order."""
import torch

def canonical_widen(state,seed):
    generator=torch.Generator().manual_seed(seed+336000)
    out={}
    def split(value):
        noise=torch.randn(value.shape,generator=generator)*.001
        return torch.cat([value*.5+noise,value*.5-noise],1)
    for name in sorted(state):
        value=state[name]
        if name.startswith(('pitch_emb.','interval_emb.','numeric.')):v=value.clone()
        elif name in ('input.weight','input.bias'):v=torch.cat([value,value],0)
        elif name in ('position.weight','next_pitch.weight','duration_emb.weight'):v=torch.cat([value,value],1)
        elif name.startswith('rnn.'):
            v=torch.cat([torch.cat([gate,gate],0) for gate in value.chunk(3,0)],0)
            if 'weight_' in name:v=split(v)
        elif name.endswith('.weight') and name.split('.')[0] in ('pitch','interval','duration','wait'):v=split(value)
        else:v=value.clone()
        out[name]=v.contiguous()
    return out
