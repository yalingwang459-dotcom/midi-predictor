"""Exact main-note tie resolution for evaluation; no pitch choice or rhythm repair."""
import copy
from fractions import Fraction

def resolve_ties(events):
    music = [(i,e) for i,e in enumerate(events) if e['kind'] in ['note','rest','skip','multirest']]
    music.sort(key=lambda item:(Fraction(item[1]['onset_quarters']),Fraction(item[1]['grace_offset_quarters'])))
    keys=[(e['onset_quarters'],e['grace_offset_quarters']) for _,e in music]
    if len(set(keys))!=len(keys):raise ValueError('Simultaneous source music events')
    ties={}
    for i,e in enumerate(events):
        if e['kind']=='tie':
            key=e['onset_quarters'],e['grace_offset_quarters']
            if key in ties:raise ValueError('Duplicate tie marker')
            ties[key]=i
    consumed=set();used=set();out=[];chains=[];position=0
    while position<len(music):
        original_index,e=music[position];result=copy.deepcopy(e);chain=[original_index]
        key=e['onset_quarters'],e['grace_offset_quarters']
        while key in ties:
            if e['kind']!='note' or e['is_grace']:raise ValueError('Tie on silence/grace unsupported')
            used.add(key)
            if position+1>=len(music):raise ValueError('Unterminated tie')
            next_index,nxt=music[position+1]
            if nxt['kind']!='note' or nxt['is_grace'] or nxt['pitch_midi']!=e['pitch_midi']:raise ValueError('Tie changes pitch or crosses silence/grace')
            if Fraction(nxt['onset_quarters'])!=Fraction(e['onset_quarters'])+Fraction(e['duration_quarters']):raise ValueError('Tie has gap/overlap')
            if nxt['meter']!=e['meter']:raise ValueError('Tie crossing meter change unsupported')
            result['duration_quarters']=str(Fraction(result['duration_quarters'])+Fraction(nxt['duration_quarters']))
            consumed.add(next_index);chain.append(next_index);position+=1;e=nxt;key=e['onset_quarters'],e['grace_offset_quarters']
        out.append(result)
        if len(chain)>1:chains.append(dict(source_event_indices=chain,onset_quarters=result['onset_quarters'],pitch_midi=result['pitch_midi'],duration_quarters=result['duration_quarters']))
        position+=1
    if set(ties)!=used:raise ValueError('Tie marker without unique note')
    out.extend(copy.deepcopy(e) for e in events if e['kind'] not in ['note','rest','skip','multirest','tie'])
    out.sort(key=lambda e:(Fraction(e['onset_quarters']),Fraction(e['grace_offset_quarters'])))
    return out,chains
