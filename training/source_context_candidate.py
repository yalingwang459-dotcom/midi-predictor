"""Causal candidate inputs within one source Voice; no training admission."""
from fractions import Fraction as F
from .source_voice_contract import source_voice_contract
from .adjacent_written_attack import adjacent_features
from .observed_meter import vector

def candidate_contexts(events):
 contract=source_voice_contract(events);history=[];result=[];previous_end=None
 silences=[e for e in events if e['kind'] in ('rest','skip','multirest') and F(e['duration_quarters'])>0]
 def silence_between(a,b):
  selected=sorted([e for e in silences if a<=F(e['onset_quarters'])<b],key=lambda e:F(e['onset_quarters']));clock=a
  for e in selected:
   if F(e['onset_quarters'])!=clock or e['is_grace']:return None
   clock+=F(e['duration_quarters'])
  return selected if clock==b else None
 def observed(e,role,pitch):
  return dict(token=dict(role=role,pitch=pitch,written_duration_quarters=e['duration_quarters']),meter=e['meter'],phase=e['bar_position_quarters'],onset=e['onset_quarters'])
 for group,link in zip(contract['groups'],contract['links']):
  at=F(group['onset_quarters']);safe=len(group['pitches'])==1 and not any(group[k] for k in ['has_grace','has_tie_marker','possibly_tied_continuation']) and isinstance(group['pitches'][0],int) and not isinstance(group['pitches'][0],bool) and 0<=group['pitches'][0]<=127
  record=dict(current_group=link['current_group'],source_link_status=link['status'],input=None,target=None,context_reset=None,training_ready=False)
  if not safe:
   history=[];previous_end=None;record['context_reset']='unsupported_current_source_group';result.append(record);continue
  if previous_end is not None:
   between=silence_between(previous_end,at) if previous_end<=at else None
   if between is None:history=[];record['context_reset']='unrepresented_gap_or_overlap'
   else:
    history.extend(observed(e,e['kind'],None) for e in between)
  if not history and record['context_reset'] is None:record['context_reset']='genuine_partial_source_observation'
  e=events[group['note_event_indices'][0]];history.append(observed(e,'note',group['pitches'][0]));history=history[-64:];previous_end=at+F(e['duration_quarters'])
  tokens=[x['token'] for x in history];features=[a+vector(x['meter'],x['phase'])+[0 if x['token']['pitch'] is None else x['token']['pitch']/127] for a,x in zip(adjacent_features(tokens),history)]
  record['input']=dict(observed=tokens,source_onsets=[x['onset'] for x in history],timing=[dict(meter=x['meter'],phase_quarters=x['phase']) for x in history],features=features,anchor_pitch=group['pitches'][0])
  if link['status']=='unique_source_voice_link':
   nxt=contract['groups'][link['next_group']];next_event=events[nxt['note_event_indices'][0]]
   if silence_between(previous_end,F(nxt['onset_quarters'])) is not None:
    record['target']=dict(pitch=link['pitch_target'],relative_pitch=link['pitch_target']-group['pitches'][0]+127,role='note',written_duration_quarters=next_event['duration_quarters'],wait_quarters=link['gap_target'])
   else:record['target_status']='unsupported_target_gap_encoding'
  result.append(record)
 return dict(contract=contract,contexts=result,training_ready=False,scope='Source-Voice candidate tensors only; reset is a censored partial observation, never phrase/END. Target fields excluded from model inputs. No role or corpus admission inferred.')
