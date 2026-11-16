"""Admission and shared timing vocabulary for verified additional TRAIN sources."""
from fractions import Fraction as Q
import torch
from .persistent_attack_memory import completed_features
from .visible_current_note import visible_history,visible_vector
from .attack_candidate_batch import candidate_batch
from .attack_onset_delta import add_onset_labels

def admit_sources(lines,protected):
 if not lines:raise ValueError('No additional source lines')
 seen=set()
 for line in lines:
  if line.get('split')!='train_candidate' or line['group'] in protected:raise ValueError('Protected/non-TRAIN work cannot be admitted')
  if line['line'] in seen:raise ValueError('Duplicate source line')
  seen.add(line['line']);history=visible_history(line['raw_events'])
  if len(history)!=len(line['rows'])+1:raise ValueError('Incomplete source chain')
  if any(row['target']['pitch']!=history[i+1]['pitch'] for i,row in enumerate(line['rows'])):raise ValueError('Source successor mismatch')
 return lines

def shared_vocab(old,old_deltas,lines):
 result={k:list(v) if isinstance(v,list) else v for k,v in old.items()};values={'durations':set(),'waits':set(),'deltas':set()}
 for line in lines:
  for row in line['rows']:
   d=row['target']['notated_total_tied_duration_quarters']
   if d is not None:values['durations'].add(Q(d))
   timing=row['target_timing']
   if timing is not None:
    values['waits'].add(Q(timing['intervening_notated_silence_quarters']));values['deltas'].add(Q(timing['next_attack_onset_delta_quarters']))
 for k in ('durations','waits'):result[k]+=[str(v) for v in sorted(values[k]-set(map(Q,result[k])))]
 deltas=list(old_deltas)+[str(v) for v in sorted(values['deltas']-set(map(Q,old_deltas)))]
 return result,deltas

def tensorize(lines,vocab,deltas):
 for line in lines:
  history=visible_history(line['raw_events']);n=len(line['rows']);line['seq']=completed_features(history[:n]);line['metadata']=torch.tensor([visible_vector(e) for e in history[:n]])
  line['batch']=add_onset_labels(candidate_batch(line['rows'],vocab['durations'],vocab['waits']),line['rows'],deltas)
 return lines

def expand_state(saved,model):
 state=model.state_dict()
 for key,value in saved.items():
  if state[key].shape==value.shape:state[key]=value.clone()
  elif key.startswith(('heads.2.','heads.3.','heads.4.')) and state[key].shape[0]>value.shape[0] and state[key].shape[1:]==value.shape[1:]:
   state[key].zero_();state[key][:len(value)]=value
  else:raise ValueError('Unexpected parameter shape change: '+key)
 return state
