"""Source-defined voice links with explicit ambiguity; not melodic-role inference."""
from collections import defaultdict
from fractions import Fraction
import copy

def source_voice_contract(events):
    indexed=defaultdict(list);ties=set()
    for i,event in enumerate(events):
        key=Fraction(event['onset_quarters']),Fraction(event['grace_offset_quarters'])
        if event['kind']=='note':
            if Fraction(event['duration_quarters'])<=0:raise ValueError('Nonpositive source note duration')
            indexed[key].append(i)
        elif event['kind']=='tie':ties.add(key)
    orphan_ties=ties-set(indexed);keys=sorted(indexed);groups=[];continuations=set()
    for at,key in enumerate(keys):
        if key in ties:
            if at+1<len(keys):continuations.add(keys[at+1])
            for i in indexed[key]:continuations.add((key[0]+Fraction(events[i]['duration_quarters']),Fraction(0)))
    for at,key in enumerate(keys):
        ids=indexed[key];notes=[events[i] for i in ids]
        groups.append(dict(onset_quarters=str(key[0]),grace_offset_quarters=str(key[1]),note_event_indices=ids,pitches=[n['pitch_midi'] for n in notes],written_durations=[n['duration_quarters'] for n in notes],has_tie_marker=key in ties,possibly_tied_continuation=key in continuations,has_grace=any(n['is_grace'] or Fraction(n['grace_offset_quarters'])!=0 for n in notes),meters=[n['meter'] for n in notes]))
    links=[]
    for i,current in enumerate(groups):
        record=dict(current_group=i,next_group=i+1 if i+1<len(groups) else None,pitch_target=None,gap_target=None,status='no_further_observed_source_group',meaning='Source-voice structural link only; no melody-role, phrase-end or training admission inferred.')
        if i+1==len(groups):links.append(record);continue
        nxt=groups[i+1]
        if orphan_ties:status='unsupported_unmatched_tie_marker'
        elif current['has_grace'] or nxt['has_grace']:status='unsupported_grace_timing'
        elif any(g['has_tie_marker'] or g['possibly_tied_continuation'] for g in [current,nxt]):status='unsupported_tie_region'
        elif len(current['note_event_indices'])!=1:status='unsupported_current_multi_pitch'
        elif len(nxt['note_event_indices'])!=1:status='ambiguous_next_multi_pitch'
        elif any(not isinstance(p,int) or isinstance(p,bool) or not 0<=p<=127 for p in [current['pitches'][0],nxt['pitches'][0]]):status='unsupported_non_midi_pitch'
        elif current['meters'][0]!=nxt['meters'][0]:status='unsupported_meter_transition'
        else:
            gap=Fraction(nxt['onset_quarters'])-Fraction(current['onset_quarters'])-Fraction(current['written_durations'][0])
            if gap<0:status='unsupported_overlap'
            else:status='unique_source_voice_link';record.update(pitch_target=nxt['pitches'][0],gap_target=str(gap))
        record['status']=status;links.append(record)
    return dict(raw_events=copy.deepcopy(events),groups=groups,links=links,unmatched_tie_moments=[list(map(str,k)) for k in sorted(orphan_ties)],scope='No source event deleted or pitch selected from a simultaneous group. Unique link means one structurally defined next note in this notated voice, not a verified lead melody, full context/phrase or performed-order training row. Tie/grace ambiguity remains unsupported; final group is censored, not END.')
