"""Bounded-history JSON token stream overlap screen; no full JSON documents."""
from collections import deque
import re

def scan_events(events,patterns):
 stack=[];counts={str(n):0 for n in patterns};examples=[];names=[];note_arrays=0;pitch_values=0
 def emit(a,p,where):
  nonlocal pitch_values,note_arrays
  if type(p) is not int or not 0<=p<=127:a['tail'].clear();return
  pitch_values+=1;a['tail'].append(p)
  if not a['seen']:note_arrays+=1;a['seen']=True
  for n,lookup in patterns.items():
   if len(a['tail'])>=n+1:
    q=list(a['tail'])[-n-1:];key=tuple(v-q[0] for v in q)
    if key in lookup:
     counts[str(n)]+=1
     if len(examples)<12:examples.append(dict(length_intervals=n,path=where,candidate=lookup[key][:4]))
 for event,value in events:
  if event in ('map_key','string') and re.search('loeillet|op2no12',str(value),re.I):
   if len(names)<12:names.append(str(value)[:250])
  if event=='map_key':stack[-1]['key']=value;continue
  if event in ('start_map','start_array'):
   key=stack[-1].get('key','item') if stack and stack[-1]['type']=='map' else 'item';path=(stack[-1]['path']+'.' if stack else '')+str(key);stack.append(dict(type='map' if event=='start_map' else 'array',key=None,field=key,path=path,pitch=None,has_pitch=False,tail=deque(maxlen=max(patterns)+1),seen=False,observed_tail=None));continue
  if event in ('end_map','end_array'):
   obj=stack.pop()
   if not stack:continue
   parent=stack[-1]
   if obj['type']=='map' and parent['type']=='array':
    if obj['has_pitch']:emit(parent,obj['pitch'],parent['path'])
    else:parent['tail'].clear()
   elif obj['type']=='array' and parent['type']=='map' and obj['field']=='observed':parent['observed_tail']=list(obj['tail'])
   elif obj['type']=='map' and parent['type']=='map' and obj['field']=='target' and parent['observed_tail'] is not None and obj['has_pitch']:
    tmp=dict(tail=deque(parent['observed_tail'],maxlen=max(patterns)+1),seen=True);emit(tmp,obj['pitch'],parent['path']+'.observed_plus_target')
   continue
  if not stack:continue
  parent=stack[-1]
  if parent['type']=='map' and parent['key'] in ('pitch','pitch_midi'):
   parent['has_pitch']=True
   if event in ('number','integer') and value==int(value):parent['pitch']=int(value)
  elif parent['type']=='array' and parent['field']=='pitches':emit(parent,int(value) if event in ('number','integer') and value==int(value) else None,parent['path'])
 if stack:raise ValueError('Unclosed JSON stream')
 return dict(window_match_counts=counts,examples=examples,named_hits=names,recognized_pitch_values=pitch_values,note_arrays=note_arrays)
