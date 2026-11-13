"""Same-timestep notation trace with explicit source Staff identity."""
from fractions import Fraction
from .deferred_notation_observer import deferred_observer_source
from .notation_events import parse_export

def staff_observer_source(path):
 source=deferred_observer_source(path)
 old='(car tf) (cdr tf) extra (ly:context-id ctx))';new="(car tf) (cdr tf) extra (ly:context-id ctx) (ly:context-id (ly:context-find ctx 'Staff)))"
 if source.count(old)!=1:raise ValueError('Unexpected frozen observer template')
 return source.replace('~a\\n"','~a\\t~a\\n"').replace(old,new)

def read_staff_export(path):
 standard=[];identities={};anchors=[]
 for line in path.read_text().splitlines():
  fields=line.split('\t')
  if len(fields)!=14:raise ValueError('Expected14explicit Staff trace fields')
  stream=int(fields[0]);identity=dict(voice_id=fields[12],staff_id=fields[13])
  if stream in identities and identities[stream]!=identity:raise ValueError('Changing source context identity')
  identities[stream]=identity
  if fields[1]=='skip' and Fraction(fields[8])==0:anchors.append(dict(stream=stream,onset=fields[2],grace_offset=fields[3]));continue
  standard.append('\t'.join(fields[:12]))
 return parse_export('\n'.join(standard)),identities,anchors
