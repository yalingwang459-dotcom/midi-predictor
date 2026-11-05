"""Causal written-event codec. Grace offsets stay in audit data, never model input."""
from fractions import Fraction

def encode_written_events(events):
 if any(e['kind']=='tie' for e in events):raise ValueError('Ties require separate resolution')
 music=[e for e in events if e['kind'] in ('note','rest')]
 music=sorted(music,key=lambda e:(Fraction(e['onset_quarters']),Fraction(e['grace_offset_quarters'])))
 keys=[(e['onset_quarters'],e['grace_offset_quarters']) for e in music]
 if len(set(keys))!=len(keys):raise ValueError('Chord or simultaneous events require polyphonic codec')
 cursor=Fraction(0);tokens=[];trace=[]
 for event in music:
  onset=Fraction(event['onset_quarters']);duration=Fraction(event['duration_quarters']);grace=event['is_grace']
  if duration<=0:raise ValueError('Nonpositive duration')
  if event['kind']=='note' and (not isinstance(event['pitch_midi'],int) or not 0<=event['pitch_midi']<=127):raise ValueError('Invalid MIDI pitch')
  if onset!=cursor:raise ValueError('Unresolved main-clock gap or overlap')
  if grace and event['kind']!='note':raise ValueError('Grace rest requires separate codec')
  if Fraction(event['grace_offset_quarters'])>0:raise ValueError('After-grace requires separate codec')
  tokens.append(dict(role='grace' if grace else event['kind'],pitch=event['pitch_midi'] if event['kind']=='note' else None,written_duration_quarters=str(duration)))
  trace.append(event)
  if not grace:cursor+=duration
 return tokens,trace

def next_attack_rows(events,work,line):
 tokens,trace=encode_written_events(events);attack_indices=[i for i,t in enumerate(tokens) if t['role']!='rest'];rows=[]
 for previous,target in zip(attack_indices,attack_indices[1:]):
  # Input stops at the previous attack: even intervening future rests stay labels.
  prefix=tokens[max(0,previous-63):previous+1]
  rows.append(dict(canonical_work=work,split_group=work,source_line=line,observed=prefix,target=tokens[target],target_intervening_rests=tokens[previous+1:target],source_previous_event_index=previous,source_target_event_index=target,training_admitted=False))
 return rows,tokens,trace
