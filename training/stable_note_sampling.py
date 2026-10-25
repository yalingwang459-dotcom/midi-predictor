"""Reproducible model-probability decoding; no fixed repeat limit or pitch blacklist."""
import hashlib,json,math
import torch
from .note_repetition import consecutive_note_run,touching


def sample_pitch(logits,notes,timing,seed=0,temperature=.85,top_p=.9):
    if logits.shape!=(128,) or not torch.isfinite(logits).any() or torch.isnan(logits).any() or torch.isposinf(logits).any():raise ValueError('Invalid absolute pitch logits')
    if not math.isfinite(temperature) or temperature<=0 or not 0<top_p<=1 or type(seed) is not int:raise ValueError('Invalid sampling configuration')
    if not notes or len(notes)!=len(timing):raise ValueError('Invalid observed context')
    raw=logits.float().softmax(-1);distribution=((logits.float()-logits.float().max())/temperature).softmax(-1)
    order=torch.argsort(distribution,descending=True,stable=True);sorted_p=distribution[order];keep=sorted_p.cumsum(-1)-sorted_p<top_p
    candidates=order[keep];weights=distribution[candidates];weights=weights/weights.sum()
    # Absolute observed onsets are included: identical rolling model features at a
    # later cursor must not reuse the same draw and create a deterministic cycle.
    key=json.dumps(dict(version=1,seed=seed,notes=notes[-64:],timing=timing[-64:]),separators=(',',':'),allow_nan=False)
    bits=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'big')>>11
    draw=min((bits+.5)/(2**53),math.nextafter(1.,0.))
    slot=min(int(torch.searchsorted(weights.double().cumsum(-1),torch.tensor(draw,dtype=torch.double,device=weights.device),right=False)),len(candidates)-1)
    chosen=int(candidates[slot]);return chosen,dict(strategy='stable model-probability nucleus sampling',seed=seed,temperature=temperature,top_p=top_p,
        raw_best_pitch=int(raw.argmax()),selected_pitch=chosen,raw_probability=float(raw[chosen]),sampling_weight=float(weights[slot]),candidate_count=len(candidates),context_fingerprint=hashlib.sha256(key.encode()).hexdigest(),
        scope='Sampling from learned distribution,not uniform/random rule pitches or new training; stable for identical observed context/config; no guarantee of musicality or absolute bound on repeats')


def recover_pitch(logits,notes,timing,seed=0,temperature=.85,top_p=.9,next_start=None):
    """Visible decoder policy: only sample after >=3 time-adjacent same pitches. Rests reset.
    This switches selection strategy, NOT a cap: another identical pitch remains legal.
    """
    if not notes or len(notes)!=len(timing):raise ValueError('Invalid observed context')
    if logits.shape!=(128,) or not torch.isfinite(logits).any() or torch.isnan(logits).any() or torch.isposinf(logits).any():raise ValueError('Invalid absolute pitch logits')
    if not math.isfinite(temperature) or temperature<=0 or not 0<top_p<=1 or type(seed) is not int:raise ValueError('Invalid sampling configuration')
    run=consecutive_note_run(notes[-64:])
    continues=next_start is None or touching(notes[-1],(next_start,notes[-1][1],notes[-1][2],1,1))
    if run>=3 and continues:
        pitch,proof=sample_pitch(logits,notes,timing,seed,temperature,top_p)
        proof.update(time_contiguity_checked=True,next_contiguity_checked=next_start is not None,recovery_triggered=True,observed_run_length=run,trigger_rule='>=3time-adjacent same pitches switches to sampling; rests/overlaps reset; not a repetition limit')
        return pitch,proof
    raw=logits.float().softmax(-1);pitch=int(raw.argmax())
    return pitch,dict(strategy='greedy outside repeated observed context',raw_best_pitch=pitch,selected_pitch=pitch,raw_probability=float(raw[pitch]),time_contiguity_checked=True,recovery_triggered=False,observed_run_length=run,next_contiguity_checked=next_start is not None,next_time_adjacent=continues)
