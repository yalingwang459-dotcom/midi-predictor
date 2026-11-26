"""Independent raw MIDI tick pairing and candidate clock checks."""
import gzip,hashlib,io,json,tarfile
from pathlib import Path
from fractions import Fraction as F
import mido
ROOT=Path(__file__).resolve().parents[1];folder=ROOT/'training/research-archives/rolla-v294';r=json.loads((ROOT/'training/reports/rolla-v294-source.json').read_text());archive=folder/'source-compiler-midi-evidence.tar.gz';cp=folder/'candidate-events.json.gz';assert hashlib.sha256(archive.read_bytes()).hexdigest()==r['archive_sha256'];assert hashlib.sha256(cp.read_bytes()).hexdigest()==r['candidate_events_sha256'];payload=json.loads(gzip.decompress(cp.read_bytes()));lookup={(x['directory'],x['part'],x['movement']):x for x in payload};count=0;checked=[]
with tarfile.open(archive) as tar:
 for d in r['manifest']:
  raw=tar.extractfile(f"{d['directory_index']}/original/{Path(d['path']).name}").read();assert hashlib.sha256(raw).hexdigest()==d['sha256'];assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==d['git_blob']
  if d['path'].endswith('header.ly'):assert b'Public Domain' in raw
 for row in r['outputs']:
  if 'midi_file' not in row:
   raw=tar.extractfile(f"{row['directory']}/converted/part{row['part']}.log").read();assert hashlib.sha256(raw).hexdigest()==row['log_sha256'];continue
  raw=tar.extractfile(row['midi_file']).read();assert hashlib.sha256(raw).hexdigest()==row['midi_sha256'];m=mido.MidiFile(file=io.BytesIO(raw));paired=[]
  expected=f"part{row['part']}"+('' if row['movement']==1 else f"-{row['movement']-1}")+'.midi';assert Path(row['midi_file']).name==expected
  for track in m.tracks:
   clock=0;active={}
   for msg in track:
    clock+=msg.time
    if msg.type=='note_on' and msg.velocity:
     key=msg.channel,msg.note;assert key not in active;active[key]=(clock,msg.velocity)
    elif msg.type=='note_off' or (msg.type=='note_on' and not msg.velocity):
     start,vel=active.pop((msg.channel,msg.note));assert clock>start;paired.append(dict(onset_tick=start,duration_tick=clock-start,pitch=msg.note,velocity=vel,channel=msg.channel))
   assert not active
  paired.sort(key=lambda n:(n['onset_tick'],n['pitch']));overlap=any(b['onset_tick']<a['onset_tick']+a['duration_tick'] for a,b in zip(paired,paired[1:]))
  if row['eligible']:
   assert not overlap and len({n['channel'] for n in paired})==1;d=lookup[row['directory'],row['part'],row['movement']];assert paired==d['source_performance']['notes'];events=d['native_events_at80bpm'];assert len(events)==len(paired)*2;clock=F(0)
   for n,on,off in zip(paired,events[::2],events[1::2]):
    clock+=F(str(on['time']));start=F(n['onset_tick'],m.ticks_per_beat)*F(3,4);end=F(n['onset_tick']+n['duration_tick'],m.ticks_per_beat)*F(3,4);assert abs(clock-start)<F(1,10**9);assert on['inst']==off['inst']==42 and on['pitch']==off['pitch']==n['pitch'] and on['vel']==n['velocity'] and off['vel']==0;clock+=F(str(off['time']));assert abs(clock-end)<F(1,10**9);count+=1
   ps=[n['pitch'] for n in paired];cont=sum(len(set(ps[j-2:j+1]))==1 and ps[j+1]==ps[j] for j in range(2,len(ps)-1));exits=sum(len(set(ps[j-2:j+1]))==1 and ps[j+1]!=ps[j] for j in range(2,len(ps)-1));assert cont==row['repeat3_continue'] and exits==row['repeat3_exit']
  elif 'Polyphonic' in row['rejection']:assert overlap
  checked.append(dict(directory=row['directory'],part=row['part'],movement=row['movement'],raw_notes=len(paired),polyphonic=overlap,eligible=row['eligible']))
assert count==r['eligible_notes']
out=dict(complete=True,source_blob_hashes_and_PD_headers_verified=True,movement_file_mapping_checked=True,raw_midi_and_native_clock_notes_verified=count,repeat_counts_verified=True,outputs=checked,training_admitted=False,optimizer_updates=0,models_loaded=False)
(ROOT/'training/reports/rolla-v294-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='outputs'},indent=2))
