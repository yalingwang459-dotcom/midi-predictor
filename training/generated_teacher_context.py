"""Context-only teacher adapter for pitch-history labels; removes all future tokens."""
import copy
from .tokenizer import decode_event,tid
from .temporal_note_model import features


def observed_only(row,pitches=None):
    end=row['target_start']-1;n=row['context_notes'];start=end-5*n
    if n<1 or start<0:raise ValueError('Invalid observed context')
    tokens=list(row['tokens'][:end+1])
    if pitches is not None:
        if len(pitches)!=n or any(type(p) is not int or not 0<=p<=127 for p in pitches):raise ValueError('Invalid generated pitches')
        for i,p in enumerate(pitches):tokens[start+5*i+2]=tid(f'PITCH_{p}')
    return dict(tokens=tokens,target_start=end+1,context_notes=n,observed_timing=copy.deepcopy(row['observed_timing']))


def observed_features(row):
    clean=observed_only(row);end=clean['target_start']-1;n=clean['context_notes']
    notes=[decode_event(clean['tokens'][i:i+5]) for i in range(end-5*n,end,5)]
    return features(notes,clean['observed_timing'],64)


def validate_generated_cache(rows,indices,x,last,teacher,styles):
    import torch
    if x.shape!=(len(indices),64,7) or last.shape!=(len(indices),) or teacher.shape!=(len(indices),128):raise ValueError('Invalid teacher cache shape')
    if len(set(indices))!=len(indices) or any(type(i) is not int or not 0<=i<len(rows) for i in indices):raise ValueError('Invalid train index')
    if not torch.isfinite(teacher).all() or x.dtype!=torch.long or last.dtype!=torch.long:raise ValueError('Invalid teacher tensors')
    if styles!=[rows[i]['style'] for i in indices]:raise ValueError('Source style mismatch')
    for j,i in enumerate(indices):
        row=rows[i];n=row['context_notes']
        if n<4:raise ValueError('Generated cache needs4observed notes')
        if not torch.equal(x[j],torch.tensor(observed_features(observed_only(row,x[j,:n,0].tolist())))):raise ValueError('Generated pitch/rhythm encoding mismatch')
        original=torch.tensor(observed_features(row))
        if not torch.equal(original[:n-3],x[j,:n-3]):raise ValueError('Unchanged prefix modified')
        if int(last[j])!=int(x[j,n-1,0]):raise ValueError('Wrong generated last pitch')
