"""Conservative whole-source-line eligibility, no repairs or music-quality labels."""
from fractions import Fraction
from collections import Counter

def check_line(events):
 notes=[e for e in events if e['kind']=='note'];principal=[e for e in notes if not e['is_grace']];reasons=[]
 if not principal:reasons.append('no_principal_notes')
 if any(e['is_grace'] for e in notes):reasons.append('grace_representation_unresolved')
 if any(e['kind']=='tie' for e in events):reasons.append('ties_need_sounding_event_resolution')
 if any(e['pitch_midi'] is None for e in principal):reasons.append('non_integer_midi_pitch')
 counts=Counter(e['onset_quarters'] for e in principal)
 if any(n>1 for n in counts.values()):reasons.append('chord_attacks')
 ordered=sorted(principal,key=lambda e:Fraction(e['onset_quarters']))
 if any(Fraction(b['onset_quarters'])<Fraction(a['onset_quarters'])+Fraction(a['duration_quarters']) for a,b in zip(ordered,ordered[1:])):reasons.append('overlapping_notes')
 if any((Fraction(e['onset_quarters'])*24).denominator!=1 or (Fraction(e['duration_quarters'])*24).denominator!=1 for e in principal):reasons.append('not_exact_24tick_grid')
 if any(not 1<=Fraction(e['duration_quarters'])*24<=96 for e in principal):reasons.append('duration_outside_runtime_1_to_96')
 return dict(structurally_eligible=not reasons,reasons=reasons,principal_note_count=len(principal),notes=ordered if not reasons else [])

def next_event_rows(events,work,line_id):
 result=check_line(events)
 if not result['structurally_eligible']:raise ValueError('Ineligible source line; do not trim or repair')
 notes=result['notes'];rows=[]
 for index in range(1,len(notes)):
  context=notes[max(0,index-64):index];target=notes[index];last=context[-1];gap=Fraction(target['onset_quarters'])-Fraction(last['onset_quarters'])-Fraction(last['duration_quarters'])
  if not 0<=gap*24<=48:raise ValueError('Rest outside runtime limit; reject whole line')
  # No invented velocity, key, harmony or performance annotations.
  rows.append(dict(canonical_work=work,split_group=work,source_line=line_id,source_target_index=index,observed=context,target=target,next_rest_quarters=str(gap),training_admitted=False))
 return rows
