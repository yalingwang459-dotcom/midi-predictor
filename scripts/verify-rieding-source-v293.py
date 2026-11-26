"""Independent raw MIDI pairing, movement mapping and event-clock verification."""
import gzip,hashlib,io,json,tarfile
from pathlib import Path
from fractions import Fraction as F
import mido
ROOT=Path(__file__).resolve().parents[1];folder=ROOT/'training/research-archives/rieding-v293';report=json.loads((ROOT/'training/reports/rieding-v293-source.json').read_text());archive=folder/'source-conversion-midi-evidence.tar.gz';cp=folder/'candidate-events.json.gz';assert hashlib.sha256(archive.read_bytes()).hexdigest()==report['source_archive_sha256'];assert hashlib.sha256(cp.read_bytes()).hexdigest()==report['candidate_events_sha256'];payload=json.loads(gzip.decompress(cp.read_bytes()));by_movement={d['movement']:d for d in payload};counts=[]
with tarfile.open(archive) as tar:
 for manifest in report['manifest']:
  name=Path(manifest['path']).name;raw=tar.extractfile('original/'+name).read();assert hashlib.sha256(raw).hexdigest()==manifest['sha256'];assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==manifest['git_blob']
 assert b'Creative Commons Attribution 3.0' in tar.extractfile('original/header.ly').read()
 score=tar.extractfile('original/rieding_opus_35_violin_score.ly').read().decode();assert score.index('\\violinOne')<score.index('\\violinTwo')<score.index('\\violinThree')
 for movement in (1,2,3):
  name='compiled.midi' if movement==1 else f'compiled-{movement-1}.midi';raw=tar.extractfile('converted/'+name).read();row=report['movements'][movement-1];assert row['movement']==movement and hashlib.sha256(raw).hexdigest()==row['midi_sha256'];m=mido.MidiFile(file=io.BytesIO(raw));paired=[]
  for track in m.tracks:
   clock=0;active={}
   for msg in track:
    clock+=msg.time
    if msg.type=='note_on' and msg.velocity:
     key=msg.channel,msg.note;assert key not in active;active[key]=(clock,msg.velocity)
    elif msg.type=='note_off' or (msg.type=='note_on' and not msg.velocity):
     key=msg.channel,msg.note;start,vel=active.pop(key);paired.append(dict(onset_tick=start,duration_tick=clock-start,pitch=msg.note,velocity=vel,channel=msg.channel))
   assert not active
  paired.sort(key=lambda d:(d['onset_tick'],d['pitch']));overlap=any(b['onset_tick']<a['onset_tick']+a['duration_tick'] for a,b in zip(paired,paired[1:]));assert row['eligible']==(not overlap)
  if row['eligible']:
   data=by_movement[movement];assert paired==data['source_performance']['notes'];native=data['native_events_at80bpm'];assert len(native)==len(paired)*2;clock=F(0)
   for n,on,off in zip(paired,native[::2],native[1::2]):
    clock+=F(str(on['time']));start=F(n['onset_tick'],m.ticks_per_beat)*F(3,4);end=F(n['onset_tick']+n['duration_tick'],m.ticks_per_beat)*F(3,4);assert abs(clock-start)<F(1,10**10);assert on['inst']==off['inst']==41 and on['pitch']==off['pitch']==n['pitch'] and on['vel']==n['velocity'] and off['vel']==0;clock+=F(str(off['time']));assert abs(clock-end)<F(1,10**10)
  counts.append(dict(movement=movement,raw_notes=len(paired),polyphony_detected=overlap,eligible=row['eligible']))
assert sum(d['raw_notes'] for d in counts if d['eligible'])==report['total_eligible_notes']==533
out=dict(complete=True,original_blob_hashes_and_license_verified=True,movement_filename_mapping_verified=True,independent_raw_midi_event_and_clock_checks=True,movements=counts,eligible_native_notes=533,training_admitted=False,models_loaded=False,optimizer_updates=0)
(ROOT/'training/reports/rieding-v293-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
