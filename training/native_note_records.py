"""Training-only note records independent of absolute POS token span."""
import torch
from .temporal_note_model import features
from .interval_note_model import unpack

def unpack_record(row):
 if 'note_context' in row:
  notes=[tuple(n) for n in row['note_context']];target=tuple(row['note_target'])
  if not 1<=len(notes)<=64 or len(notes)!=len(row['observed_timing']):raise ValueError('Invalid native observed context')
  if any(b[0]<a[0]+a[3] for a,b in zip(notes+[target],(notes+[target])[1:])):raise ValueError('Overlapping native notes')
  return notes,target
 return unpack(row)

def batch(rows):
 xs=[];ys=[]
 for row in rows:
  notes,target=unpack_record(row);xs.append(features(notes,row['observed_timing'],64));ys.append([target[2]-notes[-1][2]+127,max(0,target[0]-notes[-1][0]-notes[-1][3]),target[3],min(15,target[4]//8)])
 return torch.tensor(xs),torch.tensor(ys)

def recover_history(row,source_lookup,predecessors,timing_lookup):
 """Extend only through uniquely linked validated past-source edges.

 Preserve every original event/target tick. Older durations use original source
 endpoints quantized relative to the SAME original origin, including negatives;
 shifting all ticks together afterwards changes no relative feature or label.
 """
 notes,target=unpack(row);original=list(notes);origin=row['source_context_start'];onsets=row['source_context_onsets'];key=lambda t,p:(round(t,8),p)
 first=key(onsets[0],notes[0][2]);extra=[];phases=[];visited={key(t,n[2]) for t,n in zip(onsets,notes)}
 while len(notes)+len(extra)<64:
  choices=predecessors.get(first,set())
  if len(choices)!=1:break
  prior=next(iter(choices))
  if prior in visited or prior not in source_lookup or prior not in timing_lookup or first not in timing_lookup:break
  if timing_lookup[prior] is None or timing_lookup[first] is None or timing_lookup[prior][0]!=timing_lookup[first][0]:break
  n=source_lookup[prior];start=round((n['start_beat']-origin)*24);end=round((n['start_beat']+n['duration_beats']-origin)*24);duration=end-start;next_event=extra[-1] if extra else notes[0]
  if not 1<=duration<=96 or start+duration>next_event[0] or not 0<=next_event[0]-(start+duration)<=768:break
  if n['start_beat']>=onsets[0]:break
  extra.append((start,0,n['pitch'],duration,n['velocity']));phases.append(timing_lookup[prior]);visited.add(prior);first=prior
 combined=list(reversed(extra))+notes;timing=list(reversed(phases))+row['observed_timing'];shift=-combined[0][0];combined=[(n[0]+shift,*n[1:]) for n in combined];target=(target[0]+shift,*target[1:])
 record={k:v for k,v in row.items() if k not in ('tokens','target_start','source_context_onsets')};record.update(note_context=combined,note_target=target,observed_timing=timing,context_notes=len(combined),parent_context_notes=len(original),encoding='native-note-history-v51')
 # All original suffix features and supervised labels remain intact except the
 # boundary interval/gap that is intentionally revealed by added older history.
 unpack_record(record)
 return record
