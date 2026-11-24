"""Causal visible repeat-run cue in an unused input, no decoder rule or cap."""
import math
import torch
from .relative_midi_model import RelativeMidiModel
NORMALIZER=math.log(33.)

def run_features(sequence):
 p=sequence['pitch'];known=sequence['timing'][:,1].bool();out=[];run=1
 for i in range(len(p)):
  run=run+1 if i and bool(known[i]) and int(p[i])==int(p[i-1]) else 1
  out.append(math.log(run)/NORMALIZER)
 return sequence['timing'].new_tensor(out)

class RepeatRunMidiModel(RelativeMidiModel):
 def __init__(self,durations,waits,deltas,enabled):
  super().__init__(durations,waits,deltas,True);self.run_enabled=enabled
 def embed(self,sequence):
  x=super().embed(sequence)
  if self.run_enabled:x[:,35]=run_features(sequence)
  return x
 def cache_init(self,history):
  cache,z=super().cache_init(history);run=1
  for a,b in zip(reversed(history[:-1]),reversed(history[1:])):
   if a['role']!='note_attack' or b['role']!='note_attack' or a['pitch']!=b['pitch']:break
   run+=1
  cache['repeat_run']=run;return cache,z
 def cache_advance(self,cache,event,observed_previous_duration='UNCHANGED'):
  run=cache['repeat_run']+1 if cache['event']['role']==event['role']=='note_attack' and cache['event']['pitch']==event['pitch'] else 1
  result,_=super().cache_advance(cache,event,observed_previous_duration);result['repeat_run']=run
  result['current'][35]=math.log(run)/NORMALIZER if self.run_enabled else 0.
  return result,self.cache_query(result)

def neutral_parent(state):
 result={k:v.clone() for k,v in state.items()};result['rnn.weight_ih_l0'][:,35]=0.;return result
