"""One observation contract for Studio MIDI requests and future MIDI-task training.

A piano-roll rectangle supplies its currently written full duration. There are
no score grace roles, outgoing tie symbols or implicit pickup phase in this API.
This does not guess score meter/tempo or claim MIDI phase is notated downbeat.
"""
import math
from fractions import Fraction as Q

def midi_note_history(notes,meter):
 if not isinstance(meter,(list,tuple)) or len(meter)!=2 or any(type(x) is not int for x in meter) or not 1<=meter[0]<=16 or meter[1] not in (2,4,8,16):raise ValueError('Invalid MIDI observation meter')
 if not notes:raise ValueError('Empty MIDI note history')
 bar=Q(meter[0]*4,meter[1]);out=[];previous=None
 for note in notes:
  pitch=note['pitch'];start=note['start_beat'];duration=note['duration_beats']
  if type(pitch) is not int or not 0<=pitch<=127 or isinstance(start,bool) or isinstance(duration,bool) or not isinstance(start,(int,float)) or not isinstance(duration,(int,float)) or not math.isfinite(start) or not math.isfinite(duration) or start<0 or duration<=0:raise ValueError('Invalid MIDI observation note')
  onset=Q(str(start));length=Q(str(duration))
  if previous is not None and onset<=previous:raise ValueError('MIDI observation requires distinct chronological attacks')
  out.append(dict(pitch=pitch,role='note_attack',onset_quarters=str(onset),meter=list(meter),bar_position_quarters=str(onset%bar),known_duration_quarters=str(length),visible_local_duration_quarters=str(length),visible_outgoing_tie=False));previous=onset
 return out

def history_window(history,index,length):
 """Contiguous observed past only. Recompute model features on this window;
 never slice already-encoded recurrent states from the complete work.
 """
 if type(index) is not int or not 0<=index<len(history) or type(length) is not int or length<1:raise ValueError('Invalid MIDI history window')
 return [dict(e,meter=list(e['meter'])) for e in history[max(0,index-length+1):index+1]]

def runtime_window_notes(notes,index,length,meter):
 """Rebase an observed contiguous MIDI suffix by whole bars only.

 Only notes <=index determine the window and origin. This preserves MIDI phase,
 not a guessed notated pickup. Durations/velocities/pitches remain untouched.
 """
 if type(index) is not int or not 0<=index<len(notes) or type(length) is not int or length<1:raise ValueError('Invalid runtime MIDI window')
 # Validate without consulting any future note.
 selected=[dict(n) for n in notes[max(0,index-length+1):index+1]]
 midi_note_history(selected,meter)
 bar=Q(meter[0]*4,meter[1]);first=Q(str(selected[0]['start_beat']));origin=(first//bar)*bar
 for n in selected:n['start_beat']=float(Q(str(n['start_beat']))-origin)
 return selected,str(origin)
