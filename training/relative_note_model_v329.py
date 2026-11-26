"""Pitch readout experiment: every legal MIDI pitch remains available.

Relative decoding reuses the learned 255-bin interval head and gathers the
128 intervals leading to MIDI pitches 0..127 from the last observed pitch.
This is support mapping, not a repeat cap or a pitch-range music rule.
"""
import torch
from training.macro_note_model_v324 import MacroNoteModel, encode_batch

class RelativeNoteModel(MacroNoteModel):
    def __init__(self, durations, waits, mode):
        super().__init__(durations, waits)
        assert mode in ('absolute', 'relative')
        self.mode = mode

    def pitch_logits(self, h, last_pitch):
        if self.mode == 'absolute':
            return self.pitch(h)
        indices = torch.arange(128)[None] - last_pitch[:, None] + 127
        return self.interval(h).gather(1, indices)

def logits(model, tensors, ids):
    h = encode_batch(model, tensors, ids)
    p = tensors['pitch'][ids]
    last = p[torch.arange(len(ids)), tensors['lengths'][ids]-1]
    return h, model.pitch_logits(h, last)

def loss(model, tensors, ids):
    h, p = logits(model, tensors, ids)
    y = tensors['y'][ids]
    assert bool((y >= 0).all())
    _, d, w, interval = model.heads(h, y[:,0], y[:,1])
    ce = torch.nn.functional.cross_entropy
    return ce(p,y[:,0]) + .25*(ce(d,y[:,1])+ce(w,y[:,2])+ce(interval,y[:,3]))

def score(model, tensors, ids):
    model.eval(); correct=0; nll=0.
    with torch.inference_mode():
        for start in range(0,len(ids),256):
            batch=ids[start:start+256]
            _,p=logits(model,tensors,batch)
            y=tensors['y'][batch,0]
            correct+=int((p.argmax(-1)==y).sum())
            nll+=float(torch.nn.functional.cross_entropy(p,y,reduction='sum'))
    return dict(n=len(ids),correct=correct,pitch_nll=nll/len(ids))
