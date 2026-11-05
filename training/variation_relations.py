"""Descriptive source motif witnesses; never inferred melody/function labels."""
from fractions import Fraction

def note_runs(events,start,end):
 """Keep single-note principal attacks; split at chords, ties and ornaments.

 Gaps between unambiguous attacks remain explicit, including written rests/skips.
 No chord selection, grace deletion through a connection, or tie retrigger labels.
 """
 start,end=Fraction(start),Fraction(end);groups={};barriers=set()
 for e in events:
  t=Fraction(e['onset_quarters'])
  if not start<=t<end:continue
  if e['kind']=='tie' or e['kind']=='note' and e['is_grace']:barriers.add(t)
  if e['kind']=='note' and not e['is_grace']:groups.setdefault(t,[]).append(e)
 runs=[];run=[]
 for t,notes in sorted(groups.items()):
  if len(notes)!=1 or t in barriers:
   if run:runs.append(run);run=[]
   continue
  e=notes[0];d=Fraction(e['duration_quarters'])
  if t+d>end:
   if run:runs.append(run);run=[]
   continue
  if run:
   prev=run[-1];pt=Fraction(prev['onset_quarters']);pe=pt+Fraction(prev['duration_quarters'])
   if pe>t or any(pt<b<=t for b in barriers):runs.append(run);run=[]
  run.append(e)
 if run:runs.append(run)
 return runs

def transitions(run,include_rhythm):
 tokens=[]
 for a,b in zip(run,run[1:]):
  interval=b['pitch_midi']-a['pitch_midi']
  token=(interval,)
  if include_rhythm:
   duration=Fraction(a['duration_quarters']);following=Fraction(b['duration_quarters']);gap=Fraction(b['onset_quarters'])-Fraction(a['onset_quarters'])-duration
   assert gap>=0
   token+=(str(duration),str(following),str(gap))
  tokens.append(token)
 return tokens

def longest_witness(left_runs,right_runs,include_rhythm=True):
 best=None;length=0
 for li,left in enumerate(left_runs):
  a=transitions(left,include_rhythm)
  for ri,right in enumerate(right_runs):
   b=transitions(right,include_rhythm);previous=[0]*(len(b)+1)
   for i,x in enumerate(a):
    current=[0]*(len(b)+1)
    for j,y in enumerate(b):
     if x==y:
      current[j+1]=previous[j]+1;n=current[j+1]
      if n>length:
       length=n;best=(li,ri,i-n+1,j-n+1)
    previous=current
 if best is None:return dict(matched_transitions=0,witness=None)
 li,ri,i,j=best;a=left_runs[li][i:i+length+1];b=right_runs[ri][j:j+length+1]
 return dict(matched_transitions=length,witness=dict(left=a,right=b,uniform_transposition=b[0]['pitch_midi']-a[0]['pitch_midi'],pitch_intervals=[t[0] for t in transitions(a,False)],meaning='Exact local source resemblance, not a learned transformation, formal alignment or quality label.'))
