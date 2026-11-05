"""Exact ticks from a monophonic MIDI reference; never repairs polyphony or notes."""
import mido

def read_monophonic_midi(path):
 midi=mido.MidiFile(path)
 if midi.ticks_per_beat<=0:raise ValueError('SMPTE timing unsupported')
 active={};notes=[];at=0;tempos=[];meters=[];keys=[];programs=[]
 for msg in mido.merge_tracks(midi.tracks):
  at+=msg.time
  if msg.type=='set_tempo':tempos.append(dict(tick=at,microseconds_per_quarter=msg.tempo))
  elif msg.type=='time_signature':meters.append(dict(tick=at,numerator=msg.numerator,denominator=msg.denominator))
  elif msg.type=='key_signature':keys.append(dict(tick=at,key=msg.key))
  elif msg.type=='program_change':programs.append(dict(tick=at,channel=msg.channel,program=msg.program))
  elif msg.type=='note_on' and msg.velocity:
   k=(msg.channel,msg.note)
   if k in active:raise ValueError('Overlapping attack of same pitch')
   if msg.channel==9:raise ValueError('Percussion is not solo pitched reference')
   active[k]=(at,msg.velocity)
  elif msg.type=='note_off' or (msg.type=='note_on' and not msg.velocity):
   k=(msg.channel,msg.note)
   if k not in active:raise ValueError('Unmatched note off')
   start,velocity=active.pop(k)
   if at<=start:raise ValueError('Nonpositive duration')
   notes.append(dict(onset_tick=start,duration_tick=at-start,pitch=msg.note,velocity=velocity,channel=msg.channel))
 if active or not notes:raise ValueError('Unterminated or empty reference')
 notes.sort(key=lambda n:(n['onset_tick'],n['pitch']))
 if len({n['channel'] for n in notes})!=1:raise ValueError('More than one instrument channel')
 if any(b['onset_tick']<a['onset_tick']+a['duration_tick'] for a,b in zip(notes,notes[1:])):raise ValueError('Polyphonic reference; refusing voice extraction')
 return dict(ticks_per_quarter=midi.ticks_per_beat,notes=notes,tempos=tempos,meters=meters,keys=keys,programs=programs,last_note_end_tick=max(n['onset_tick']+n['duration_tick'] for n in notes),track_end_tick=at)

def relative_segment(notes,start_tick,end_tick):
 segment=[]
 for n in notes:
  a=n['onset_tick'];b=a+n['duration_tick']
  if a<start_tick<b or a<end_tick<b:raise ValueError('Segment would cut a held note')
  if start_tick<=a<end_tick:segment.append((a-start_tick,n['pitch'],n['duration_tick'],n['velocity']))
 return segment
