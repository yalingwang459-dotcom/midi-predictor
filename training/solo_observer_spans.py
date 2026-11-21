"""Supported spans of verified solo compiler observations; no invented grace/tie timing."""
from fractions import Fraction as Q

def solo_spans(events,minimum=17):
 if minimum<2:raise ValueError('Minimum two notes')
 raw=[];attack=0
 for source_index,e in enumerate(events):
  kind=e['kind'];is_attack=kind=='note';row=dict(source_event_index=source_index,source_attack_index=attack if is_attack else None,kind=kind,onset=Q(e['onset_quarters']),duration=Q(e['duration_quarters']),phase=Q(e['bar_position_quarters']),meter=tuple(e['meter']),pitch=e['pitch_midi'],supported=False)
  if is_attack:
   attack+=1;row['supported']=not e['is_grace'] and Q(e['grace_offset_quarters'])==0 and type(e['pitch_midi']) is int and 0<=e['pitch_midi']<=127 and row['duration']>0
  raw.append(row)
 pending=[];spans=[];discarded=[]
 def flush():
  nonlocal pending
  if pending:
   if len(pending)>=minimum:spans.append(pending)
   else:discarded.append(dict(first_attack=pending[0]['source_attack_index'],notes=len(pending)))
  pending=[]
 for row in raw:
  if row['kind']=='note':
   if not row['supported']:flush();continue
   if pending:
    a=pending[-1];barlen=Q(row['meter'][0]*4,row['meter'][1]);aligned=((row['onset']-a['onset'])%barlen)==((row['phase']-a['phase'])%barlen)
    if row['source_attack_index']!=a['source_attack_index']+1 or row['meter']!=a['meter'] or row['onset']<a['onset']+a['duration'] or not aligned:flush()
   pending.append(row)
  elif row['kind'] in ('tie','bar') or row['kind'] not in ('rest','skip','multirest','articulation','slur'):
   flush()
 flush();return dict(spans=spans,discarded=discarded,raw=raw)
