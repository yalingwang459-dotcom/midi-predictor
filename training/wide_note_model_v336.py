"""Width128/256 relative GRU with approximately function-preserving widening."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

class WideNoteModel(nn.Module):
    def __init__(self,durations,waits,width):
        super().__init__();assert width in (128,256);self.width=width
        self.pitch_emb=nn.Embedding(128,48);self.interval_emb=nn.Embedding(256,24)
        self.numeric=nn.Sequential(nn.Linear(3,32),nn.Tanh());self.input=nn.Linear(104,width);self.position=nn.Embedding(16,width)
        self.rnn=nn.GRU(width,width,2,batch_first=True,dropout=.1)
        self.pitch=nn.Linear(width,128);self.interval=nn.Linear(width,255);self.next_pitch=nn.Embedding(128,width)
        self.duration=nn.Linear(width,durations);self.duration_emb=nn.Embedding(durations,width);self.wait=nn.Linear(width,waits)

    def encode(self,pitch,interval,numeric,lengths):
        x=torch.cat([self.pitch_emb(pitch),self.interval_emb(interval),self.numeric(numeric)],-1)
        x=self.input(x).tanh()+self.position(torch.arange(16))[None]
        packed=pack_padded_sequence(x,lengths,batch_first=True,enforce_sorted=False)
        _,h=self.rnn(packed);return h[-1]

    def heads(self,h,next_pitch,next_duration):
        c=h+self.next_pitch(next_pitch)
        return self.pitch(h),self.duration(c.tanh()),self.wait((c+self.duration_emb(next_duration)).tanh()),self.interval(h)

    def pitch_logits(self,h,last_pitch):
        return self.interval(h).gather(1,torch.arange(128)[None]-last_pitch[:,None]+127)

def widen(state,seed):
    """Duplicate units, split outgoing columns; zero-sum noise breaks symmetry.

    Equal duplicated inputs cancel each +/- noise pair in real arithmetic.
    Float32 equivalence is measured, not claimed bit-exact; dropout training is
    not function-equivalent because the duplicated units get independent masks.
    """
    generator=torch.Generator().manual_seed(seed+336000)
    result={}
    def split_columns(value):
        noise=torch.randn(value.shape,generator=generator)*.001
        return torch.cat([value*.5+noise,value*.5-noise],1)
    for name,value in state.items():
        if name.startswith(('pitch_emb.','interval_emb.','numeric.')):
            out=value.clone()
        elif name=='input.weight':out=torch.cat([value,value],0)
        elif name=='input.bias':out=torch.cat([value,value],0)
        elif name in ('position.weight','next_pitch.weight','duration_emb.weight'):
            out=torch.cat([value,value],1)
        elif name.startswith('rnn.'):
            # Gate order r,z,n must be preserved inside each new256-unit gate.
            duplicated=torch.cat([torch.cat([gate,gate],0) for gate in value.chunk(3,0)],0)
            out=split_columns(duplicated) if 'weight_' in name else duplicated
        elif name.endswith('.weight') and name.split('.')[0] in ('pitch','interval','duration','wait'):
            out=split_columns(value)
        else:out=value.clone()
        result[name]=out.contiguous()
    return result
