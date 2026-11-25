"""Research input encoding only; does not load Notochord or predict MIDI notes.
Strict monophonic, non-overlapping observed-prefix subset. The query clock is
last known note END, unlike the existing onset-delta backend. No silent retiming.
"""
import math
from fractions import Fraction as Q

def encode_event_prefix(notes,index,tempo,program=0):
 if type(index) is not int or not 0<=index<len(notes):raise ValueError('Invalid observed prefix index')
 if isinstance(tempo,bool) or not isinstance(tempo,(int,float)) or not math.isfinite(tempo) or tempo<=0:raise ValueError('Positive finite tempo required')
 if type(program) is not int or not 0<=program<=127:raise ValueError('GM program must be0..127')
 selected=[dict(n) for n in notes[:index+1]];seconds_per_beat=Q(60)/Q(str(tempo));events=[];previous_start=None;previous_end=None
 for i,n in enumerate(selected):
  pitch=n['pitch'];velocity=n['velocity'];start=n['start_beat'];duration=n['duration_beats']
  if type(pitch) is not int or not 0<=pitch<=127 or type(velocity) is not int or not 1<=velocity<=127:raise ValueError('Invalid note pitch/velocity')
  for value in (start,duration):
   if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):raise ValueError('Invalid note time')
  s,d=Q(str(start)),Q(str(duration));end=s+d
  if s<0 or d<=0:raise ValueError('Invalid note onset/duration')
  if previous_start is not None and (s<=previous_start or s<previous_end):raise ValueError('Strict mono prefix excludes chords and overlaps; notes are not flattened or retimed')
  events.extend([(s*seconds_per_beat,1,i,dict(inst=program+1,pitch=pitch,vel=velocity)),(end*seconds_per_beat,0,i,dict(inst=program+1,pitch=pitch,vel=0))]);previous_start=s;previous_end=end
 events.sort(key=lambda e:(e[0],e[1],e[2]));result=[];clock=Q(0)
 for at,kind,i,event in events:
  result.append(dict(**event,time=float(at-clock)));clock=at
 return dict(events=result,query_clock_seconds=float(clock),query_clock_beat=float(previous_end),input_notes=len(selected),scope='Observed completed rectangles only; end-of-last-note clock, not existing onset-delta semantics; no model inference or full predicted rectangle.')

def decode_complete_events(events,tempo,program=0):
 """Roundtrip recorded complete input events; never invent a missing NoteOff."""
 if isinstance(tempo,bool) or not isinstance(tempo,(int,float)) or not math.isfinite(tempo) or tempo<=0:raise ValueError('Invalid tempo')
 if type(program) is not int or not 0<=program<=127:raise ValueError('Invalid program')
 clock=Q(0);active=None;notes=[]
 for e in events:
  dt=e['time'];pitch=e['pitch'];vel=e['vel']
  if e['inst']!=program+1 or type(pitch) is not int or not 0<=pitch<=127 or type(vel) is not int or not 0<=vel<=127:raise ValueError('Wrong instrument or event values')
  if isinstance(dt,bool) or not isinstance(dt,(int,float)) or not math.isfinite(dt) or dt<0:raise ValueError('Invalid event delta seconds')
  clock+=Q(str(dt))
  if vel:
   if active is not None:raise ValueError('Overlapping NoteOn not supported; no note is skipped')
   active=(pitch,vel,clock)
  else:
   if active is None or active[0]!=pitch:raise ValueError('Unmatched NoteOff')
   p,v,start=active
   if clock<=start:raise ValueError('Nonpositive duration')
   notes.append(dict(pitch=p,velocity=v,start_beat=float(start*Q(str(tempo))/60),duration_beats=float((clock-start)*Q(str(tempo))/60)));active=None
 if active is not None:raise ValueError('Incomplete event sequence; duration is unknown')
 return notes
