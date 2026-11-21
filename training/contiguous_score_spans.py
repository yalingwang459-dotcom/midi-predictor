"""Notation-order supported spans; unsupported attacks are boundaries, never skipped successors."""
from fractions import Fraction as Q
from music21 import stream,meter,bar,repeat,spanner,chord

def supported_spans(part,minimum=17):
 if minimum<2:raise ValueError('At least two source attacks required')
 measures=list(part.getElementsByClass(stream.Measure))
 if not measures:raise ValueError('Missing source measures')
 ending_edges=set()
 for bracket in part.spannerBundle.getByClass(spanner.RepeatBracket):
  selected=list(bracket.getSpannedElements())
  if selected:ending_edges.update((id(selected[0]),id(selected[-1])))
 raw=[];current=None;cursor=Q(measures[0].paddingLeft);attack=0
 for mi,m in enumerate(measures):
  signatures=list(m.recurse().getElementsByClass(meter.TimeSignature));mid_meter=False;changed=False
  for ts in signatures:
   if Q(ts.getOffsetInHierarchy(m))!=0:mid_meter=True
   value=(ts.numerator,ts.denominator);changed|=current is not None and value!=current;current=value
  if current is None:raise ValueError('Missing explicit source meter')
  length=Q(current[0]*4,current[1]);navigation=bool(list(m.recurse().getElementsByClass(repeat.RepeatExpression)))
  irregular=mi not in (0,len(measures)-1) and Q(m.duration.quarterLength)!=length
  def boundary(reason,when):raw.append(dict(kind='boundary',reason=reason,onset=when,duration=Q(0),meter=current,source_measure=mi,source_attack_index=None,bar_phase=Q(0)))
  if changed or id(m) in ending_edges or isinstance(m.leftBarline,bar.Repeat):boundary('meter_or_navigation_boundary',cursor)
  if mid_meter or navigation or irregular:boundary('unsupported_measure_boundary',cursor)
  for n in m.recurse().notes:
   offset=Q(n.getOffsetInHierarchy(m));start=cursor+offset;duration=Q(n.duration.quarterLength);phase=offset+(Q(m.paddingLeft) if mi==0 else 0);kind='note';p=None
   if mid_meter or navigation or irregular:kind='unsupported_measure'
   elif n.duration.isGrace:kind='grace'
   elif isinstance(n,chord.Chord):kind='chord'
   elif n.tie is not None:kind='tied_attack'
   else:
    value=n.pitch.midi
    if value!=int(value) or not 0<=value<=127:kind='non_midi_pitch'
    elif duration<=0 or start<0 or not 0<=phase<length:kind='invalid_source_timing'
    else:p=int(value)
   raw.append(dict(kind=kind,pitch=p,onset=start,duration=duration,meter=current,source_measure=mi,source_attack_index=attack,bar_phase=phase));attack+=1
  cursor+=Q(m.duration.quarterLength)
  if mid_meter or navigation or irregular or id(m) in ending_edges or isinstance(m.rightBarline,bar.Repeat):boundary('meter_or_navigation_boundary',cursor)
 # Mark entire connected overlap components, retaining original source events.
 temporal=sorted([e for e in raw if e['kind']!='boundary'],key=lambda e:(e['onset'],e['source_attack_index']));component=[];end=None
 def close():
  if len(component)>1:
   for e in component:
    if e['kind']=='note':e['kind']='overlap'
 for e in temporal:
  if component and e['onset']>=end:close();component=[];end=None
  component.append(e);end=max(end if end is not None else e['onset'],e['onset']+max(Q(0),e['duration']))
 close();spans=[];discarded=[];pending=[]
 def flush():
  nonlocal pending
  if pending:
   if len(pending)>=minimum:spans.append(pending)
   else:discarded.append(dict(first_attack=pending[0]['source_attack_index'],notes=len(pending)))
  pending=[]
 for e in raw:
  if e['kind']!='note':flush();continue
  if pending and (e['source_attack_index']!=pending[-1]['source_attack_index']+1 or e['meter']!=pending[-1]['meter'] or e['onset']<pending[-1]['onset']+pending[-1]['duration']):flush()
  pending.append(e)
 flush()
 return dict(spans=spans,raw_events=raw,discarded_short_spans=discarded,minimum=minimum,order='notated_source_order_never_cross_navigation_boundaries')

def serialize(event):return {k:str(v) if isinstance(v,Q) else list(v) if k=='meter' else v for k,v in event.items()}
