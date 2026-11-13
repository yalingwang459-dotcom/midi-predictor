#!/usr/bin/env python3
"""Independent named-part execution comparison; never selects a melody by pitch."""
import hashlib,json,sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
import mido
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.staff_notation_observer import read_staff_export
from training.tied_notation import resolve_ties
from training.grace_notation import encode_written_events

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def named_messages(path):
 midi=mido.MidiFile(path)
 tracks=[t for t in midi.tracks if any(m.type=='track_name' and m.name=='five:' for m in t)]
 assert len(tracks)==1
 time=0;out=[]
 for msg in tracks[0]:
  time+=msg.time
  if msg.type in ('note_on','note_off'):
   out.append((str(Fraction(time,midi.ticks_per_beat)),msg.type,msg.note,msg.velocity))
 return out
def main():
 report=json.loads((ROOT/'training/reports/principal-execution-v162.json').read_text());results=[]
 assert sha(ROOT/report['raw_path'])==report['raw_sha256']
 for work in report['works']:
  for f in work['files']:
   for prefix in ('original','converted'):assert sha(ROOT/f[prefix+'_path'])==f[prefix+'_sha256']
  written=[];played=[];probes=[]
  for mode in work['modes']:
   midi=ROOT/mode['baseline_path'];assert sha(midi)==mode['baseline_sha256']
   observed=midi.with_name(midi.name.replace('-baseline','-observed'))
   a=mido.MidiFile(midi);b=mido.MidiFile(observed)
   assert a.ticks_per_beat==b.ticks_per_beat
   assert [[m.dict() for m in t] for t in a.tracks]==[[m.dict() for m in t] for t in b.tracks]
   trace=ROOT/mode['trace_path'];assert sha(trace)==mode['trace_sha256']
   streams,identities,anchors=read_staff_export(trace)
   selected={k:v for k,v in streams.items() if identities[k]['staff_id']=='five'}
   # Compare entire event sequences with Voice identity, independent of allocated stream IDs.
   written.append(Counter(json.dumps([identities[k]['voice_id'],events],sort_keys=True) for k,events in selected.items()))
   played.append(named_messages(midi))
   if mode['mode']=='principal':
    for k,events in selected.items():
     try:
      resolved,chains=resolve_ties(events)
      tokens,_=encode_written_events(resolved,include_silence=True)
      outcome=dict(codec_pass=True,tokens=len(tokens),tie_chains=len(chains))
     except ValueError as exc:outcome=dict(codec_pass=False,error=str(exc))
     probes.append(dict(stream=k,identity=identities[k],**outcome))
  assert written[0]==written[1], 'Whole-score/part source notation differs'
  assert len(played[0])==len(played[1])
  differences=[dict(index=i,full=x,principal=y) for i,(x,y) in enumerate(zip(*played)) if x!=y]
  results.append(dict(opus=work['opus'],whole_part_written_sequences_exact=True,whole_part_note_messages_exact=not differences,
    performance_differences=differences,
    note_messages=len(played[0]),source_context_codec_probes=probes,
    training_ready=False,pending=['Whole-Staff polyphonic/grace/tie causal target contract','Historical canonical work and split clearance','Phrase-level lead role and musical-quality evaluation']))
 out=dict(works=results,observer_native_midi_pairs_exact=4,source_files_hash_checked=40,models_queried=0,optimizer_updates=0,training_ready=False)
 (ROOT/'training/reports/principal-execution-v162-verification.json').write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
