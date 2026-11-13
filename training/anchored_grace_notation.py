"""Written-event research codec; no attack targets or tie-duration lookahead."""
import copy
from fractions import Fraction

def encode_anchored_written_events(events):
    """Keep every notehead. Grace anchors may lie inside the preceding main event.

    Grace offsets determine source order only and never enter tokens. Ties remain
    raw audit markers: these tokens are NOT independent performed attacks.
    """
    music=sorted((e for e in events if e['kind'] in ('note','rest','skip','multirest')),
                 key=lambda e:(Fraction(e['onset_quarters']),Fraction(e['grace_offset_quarters'])))
    cursor=Fraction(0);last_start=None;last_kind=None;seen=set();tokens=[];trace=[]
    for event in music:
        onset=Fraction(event['onset_quarters']);offset=Fraction(event['grace_offset_quarters'])
        duration=Fraction(event['duration_quarters']);key=(onset,offset)
        if key in seen:raise ValueError('Simultaneous music requires polyphonic codec')
        seen.add(key)
        if duration<=0:raise ValueError('Nonpositive written duration')
        grace=event['is_grace']
        if grace!=(offset!=0):raise ValueError('Inconsistent grace identity')
        if event['kind']=='note' and (type(event['pitch_midi']) is not int or not 0<=event['pitch_midi']<=127):raise ValueError('Invalid MIDI pitch')
        if grace:
            if event['kind']!='note':raise ValueError('Grace silence unsupported')
            if offset>=0:raise ValueError('Unsupported grace offset convention')
            if onset!=cursor and not (last_kind=='note' and last_start<onset<cursor):raise ValueError('Grace outside preceding main event or current boundary')
        else:
            if onset!=cursor:raise ValueError('Unresolved main-clock gap or overlap')
            last_start=onset;last_kind=event['kind'];cursor=onset+duration
        tokens.append(dict(role='grace' if grace else 'written_'+event['kind'],pitch=event['pitch_midi'] if event['kind']=='note' else None,written_duration_quarters=str(duration)))
        trace.append(copy.deepcopy(event))
    return dict(tokens=tokens,trace=trace,raw_events=copy.deepcopy(events),main_end_quarters=str(cursor),training_ready=False,
                scope='Written noteheads, including tied continuations. No attack targets or final tied durations inferred.')
