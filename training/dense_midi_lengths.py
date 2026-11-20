"""Source-only length coverage: preserve every short-context request exactly."""
import torch
SPARSE=(1,2,3,4,8,16,32)
MISSING=tuple(n for n in range(5,33) if n not in SPARSE)

def dense_lengths(requested,generator):
 if not requested or any(type(n) is not int or n not in SPARSE for n in requested):raise ValueError('Expected sparse MIDI history lengths')
 draws=torch.randint(len(MISSING),(len(requested),),generator=generator).tolist()
 return [MISSING[draws[i]] if i%2==0 and n>4 else n for i,n in enumerate(requested)]
