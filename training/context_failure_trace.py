"""Read-only masked conditional trace, never a generation policy."""
from fractions import Fraction
import torch
from .pitch_distribution_audit import describe

def describe_state(x,lengths,heads,durations,waits):
    if len(lengths)!=1:raise ValueError('Trace requires one context')
    n=int(lengths[0]);features=x[0,:n].detach().cpu();anchor=round(float(features[-1,8])*127)
    logits=heads[0][0].detach().cpu().clone();absolute=torch.arange(255)+anchor-127;logits[(absolute<0)|(absolute>127)]=-1e9
    modes=[int(h[0].detach().argmax()) for h in heads];modes[0]=int(logits.argmax())
    pitch_rows=features[(features[:,1]==0)|(features[:,1]==1)];pitches=[round(float(v)*127) for v in pitch_rows[:,8]]
    pause=heads[3][0].detach().cpu().softmax(-1);positive=[i for i,w in enumerate(waits) if i and Fraction(w)>0]
    return dict(anchor=anchor,context_events=n,context_pitch_min=min(pitches),context_pitch_max=max(pitches),last8pitches=pitches[-8:],clock_features=features[-1,3:8].tolist(),**describe(logits),mode_pitch=anchor+modes[0]-127,head_modes=modes,pause_mass=float(pause[positive].sum()),unknown_wait_mass=float(pause[0]),pause_mode=modes[3]>0 and Fraction(waits[modes[3]])>0,duration_mode=durations[modes[2]],wait_mode=waits[modes[3]])

def first_directional24(events):
    p=[e['pitch'] for e in events]
    for i in range(max(0,len(p)-23)):
        deltas=[b-a for a,b in zip(p[i:i+23],p[i+1:i+24])]
        if all(d in (1,2) for d in deltas) or all(d in (-1,-2) for d in deltas):return i
    return None
