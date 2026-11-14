"""Exact fingerprints for model input and its finite generation state."""
import hashlib,json
from fractions import Fraction as Q
import torch

def input_fingerprint(batch):
    h=hashlib.sha256()
    for key in ('pitch','role','timing','lengths'):
        value=batch[key].detach().cpu().contiguous()
        h.update(key.encode());h.update(str(value.dtype).encode());h.update(str(tuple(value.shape)).encode());h.update(value.numpy().tobytes())
    return h.hexdigest()

def finite_state_fingerprint(history):
    if not history:raise ValueError('Empty finite state')
    end=Q(history[-1]['onset_quarters']);state=[]
    for event in history[-64:]:
        meter=event['meter'];bar=Q(meter[0]*4,meter[1])
        # Include the current duration even though currently masked in input:
        # it can become visible after the next attack, so input equality alone
        # does not prove equal future transitions in the duration-enabled arm.
        state.append(dict(pitch=event['pitch'],role=event['role'],relative_onset=str(Q(event['onset_quarters'])-end),meter=meter,phase=str(Q(event['bar_position_quarters'])%bar),known_duration=event['known_duration_quarters']))
    return hashlib.sha256(json.dumps(state,sort_keys=True,separators=(',',':')).encode()).hexdigest()
