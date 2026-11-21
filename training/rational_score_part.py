"""Read original monophonic MusicXML parts with source-repeat skeleton and exact quarters."""
from fractions import Fraction as Q
from music21 import stream,bar,repeat,spanner,meter,chord
from .score_midi import measure_plan

def read_part(part):
 measures=list(part.getElementsByClass(stream.Measure))
 if not measures:raise ValueError('No source measures')
 notes=list(part.recurse().notes)
 if any(n.duration.isGrace for n in notes):raise ValueError('Source grace: exclude complete part')
 if any(isinstance(n,chord.Chord) for n in notes):raise ValueError('Source chords: exclude complete part')
 navigation=any(isinstance(getattr(m,side),bar.Repeat) for m in measures for side in ('leftBarline','rightBarline')) or bool(list(part.recurse().getElementsByClass(repeat.RepeatExpression))) or bool(part.spannerBundle.getByClass(spanner.RepeatBracket))
 plan=measure_plan(part)[1] if navigation else list(range(len(measures)))
 if not plan or any(type(i) is not int or not 0<=i<len(measures) for i in plan):raise ValueError('Invalid source navigation plan')
 active=[];current=None
 for m in measures:
  for ts in m.recurse().getElementsByClass(meter.TimeSignature):
   if Q(ts.getOffsetInHierarchy(m))!=0:raise ValueError('Mid-measure meter unsupported')
   current=(ts.numerator,ts.denominator)
  if current is None:raise ValueError('Explicit source meter required')
  active.append(current)
 if len(set(active))!=1:raise ValueError('Source meter changes: exclude complete part')
 cursor=Q(measures[0].paddingLeft);events=[];pending={};signatures=[]
 for index in plan:
  m=measures[index];signatures.append(dict(source_measure=index,onset=str(cursor),numerator=active[index][0],denominator=active[index][1]))
  voices={id(n):str(v.id) for v in m.recurse().getElementsByClass(stream.Voice) for n in v.recurse().notes}
  for n in m.recurse().notes:
   p=n.pitch.midi
   if p!=int(p) or not 0<=p<=127:raise ValueError('Non-MIDI source pitch')
   start=cursor+Q(n.getOffsetInHierarchy(m));duration=Q(n.duration.quarterLength)
   if start<0 or duration<=0:raise ValueError('Invalid source duration/onset')
   key=(voices.get(id(n),'main'),int(p));tie=n.tie.type if n.tie else None
   if tie in ('continue','stop'):
    if key not in pending or pending[key]['onset']+pending[key]['duration']!=start:raise ValueError('Noncontiguous/missing source tie')
    pending[key]['duration']+=duration
    if tie=='stop':del pending[key]
   else:
    if key in pending:raise ValueError('Unfinished source tie')
    event=dict(pitch=int(p),onset=start,duration=duration);events.append(event)
    if tie=='start':pending[key]=event
    elif tie is not None:raise ValueError('Unsupported source tie type')
  cursor+=Q(m.duration.quarterLength)
 if pending:raise ValueError('Unfinished source tie at part end')
 events.sort(key=lambda e:(e['onset'],e['pitch']))
 if any(b['onset']<a['onset']+a['duration'] for a,b in zip(events,events[1:])):raise ValueError('Overlapping source notes: exclude complete part')
 return dict(events=events,meter=list(active[0]),navigation_plan=plan,source_time_signatures=signatures,pickup_padding=str(Q(measures[0].paddingLeft)))
