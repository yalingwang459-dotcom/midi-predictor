"""Verify local source octave/subdivision relations without changing either voice."""
from fractions import Fraction

def expansion_witness(reference, observed):
 """All observed attacks must exactly cover the reference note's written span.

 Return observed register differences, not an inferred melody/quality label.
 No nearest-note matching, rounding, time warping or missing-event filling.
 """
 if reference['kind']!='note' or reference['is_grace']:return None
 start=Fraction(reference['onset_quarters']);duration=Fraction(reference['duration_quarters']);end=start+duration
 if duration<=0:raise ValueError('Nonpositive reference duration')
 inside=[]
 for e in observed:
  t=Fraction(e['onset_quarters'])
  if e['kind']=='tie' and start<=t<end:return None
  if e['kind'] not in ('note','rest'):continue
  if e.get('is_grace',False):
   if start<=t<end:return None
   continue
  d=Fraction(e['duration_quarters'])
  if d<=0:raise ValueError('Nonpositive observed duration')
  if t<end and t+d>start:inside.append(e)
 if not inside:return None
 inside.sort(key=lambda e:Fraction(e['onset_quarters']));cursor=start;offsets=[]
 for e in inside:
  t=Fraction(e['onset_quarters']);d=Fraction(e['duration_quarters'])
  if e['kind']!='note' or t!=cursor or t+d>end:return None
  delta=e['pitch_midi']-reference['pitch_midi']
  if delta%12:return None
  offsets.append(delta//12);cursor=t+d
 if cursor!=end:return None
 return dict(reference=reference,observed=inside,octave_offsets=offsets,duration_fractions=[str(Fraction(e['duration_quarters'])/duration) for e in inside],span_start_quarters=str(start),span_end_quarters=str(end),meaning='Verified local written octave/subdivision relation, not a melodic-function or quality label.')
