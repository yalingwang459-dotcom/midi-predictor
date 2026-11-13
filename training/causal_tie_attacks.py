"""Distinguish notated continuations from attacks without merging future lengths."""
import copy
from fractions import Fraction
from .anchored_grace_notation import encode_anchored_written_events

def causal_tie_attacks(events):
    written=encode_anchored_written_events(events)
    key=lambda e:(Fraction(e['onset_quarters']),Fraction(e['grace_offset_quarters']))
    ties={}
    for event in events:
        if event['kind']=='tie':
            moment=key(event)
            if moment in ties:raise ValueError('Duplicate tie marker')
            ties[moment]=True
    used=set();pending=None;tokens=[];attacks=[];continuations=[]
    for index,(token,event) in enumerate(zip(written['tokens'],written['trace'])):
        token=copy.deepcopy(token);moment=key(event);is_note=event['kind']=='note'
        if pending is not None:
            if event['is_grace'] or not is_note or moment!=(pending['end'],Fraction(0)) or event['pitch_midi']!=pending['pitch'] or event.get('meter')!=pending['meter']:
                raise ValueError('Tie continuation changes pitch/meter or crosses silence/grace/gap')
            token['role']='tie_continuation';continuations.append(index);pending=None
        elif is_note:
            token['role']='grace_attack' if event['is_grace'] else 'note_attack';attacks.append(index)
        if moment in ties:
            if not is_note or event['is_grace']:raise ValueError('Tie on silence/grace unsupported')
            used.add(moment)
            pending=dict(end=moment[0]+Fraction(event['duration_quarters']),pitch=event['pitch_midi'],meter=event.get('meter'))
        tokens.append(token)
    if set(ties)!=used:raise ValueError('Unmatched tie marker')
    # A visible prefix may stop before the continuation exists. Never invent END.
    return dict(tokens=tokens,attack_indices=attacks,continuation_indices=continuations,
                pending_tie_at_prefix_end=pending is not None,raw_events=copy.deepcopy(events),
                trace=written['trace'],training_ready=False,
                scope='Causal written attack identity only. No future-merged sounding duration or training rows.')
