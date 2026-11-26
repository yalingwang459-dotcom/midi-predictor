"""Independent sweep-line segmentation and native clock verification."""
import gzip,hashlib,io,json,tarfile
from pathlib import Path
from fractions import Fraction as F
import mido
ROOT=Path(__file__).resolve().parents[1];r=json.loads((ROOT/'training/reports/rolla-v295-segments.json').read_text());p=ROOT/'training/research-archives/rolla-v295/segmented-candidates.json.gz';assert hashlib.sha256(p.read_bytes()).hexdigest()==r['candidate_sha256'];segments=json.loads(gzip.decompress(p.read_bytes()));previous=json.loads((ROOT/'training/reports/rolla-v294-source.json').read_text());archive=ROOT/'training/research-archives/rolla-v294/source-compiler-midi-evidence.tar.gz';count=0;unsafe_count=short_count=0
with tarfile.open(archive) as tar:
 for inv in r['inventories']:
  output=next(d for d in previous['outputs'] if all(d[k]==inv[k] for k in ('directory','part','movement')));raw=tar.extractfile(output['midi_file']).read();assert hashlib.sha256(raw).hexdigest()==inv['midi_sha256'];m=mido.MidiFile(file=io.BytesIO(raw));clock=0;active={};notes=[]
  for msg in mido.merge_tracks(m.tracks):
   clock+=msg.time
   if msg.type=='note_on' and msg.velocity:
    key=msg.channel,msg.note;assert key not in active;active[key]=clock,msg.velocity
   elif msg.type=='note_off' or (msg.type=='note_on' and not msg.velocity):
    start,vel=active.pop((msg.channel,msg.note));notes.append(dict(onset_tick=start,duration_tick=clock-start,pitch=msg.note,velocity=vel,channel=msg.channel))
  assert not active;notes.sort(key=lambda n:(n['onset_tick'],n['pitch']));endpoints=[]
  for i,n in enumerate(notes):endpoints.extend([(n['onset_tick'],1,i),(n['onset_tick']+n['duration_tick'],0,i)])
  held=set();unsafe=set()
  for at,kind,i in sorted(endpoints):
   if kind==0:held.remove(i)
   else:
    if held:unsafe.update(held);unsafe.add(i)
    held.add(i)
  assert sorted(unsafe)==inv['unsafe_indices'];safe_runs=[];run=[]
  for i in range(len(notes)):
   if i in unsafe:
    if run:safe_runs.append(run);run=[]
   else:run.append(i)
  if run:safe_runs.append(run)
  assert [ids for ids in safe_runs if len(ids)>=17]==inv['retained_runs'];assert [ids for ids in safe_runs if len(ids)<17]==inv['short_runs'];unsafe_count+=len(unsafe);short_count+=sum(map(len,inv['short_runs']))
  for ids in inv['retained_runs']:
   s=next(d for d in segments if all(d[k]==inv[k] for k in ('directory','part','movement')) and d['source_note_indices']==ids);assert s['notes']==[notes[i] for i in ids];assert ids==list(range(ids[0],ids[-1]+1));events=s['native_events_at80bpm'];assert len(events)==2*len(ids);at=F(0)
   for n,on,off in zip(s['notes'],events[::2],events[1::2]):
    at+=F(str(on['time']));assert abs(at-F(n['onset_tick']-s['origin_tick'],m.ticks_per_beat)*F(3,4))<F(1,10**9);assert on['inst']==off['inst']==42 and on['pitch']==off['pitch']==n['pitch'] and on['vel']==n['velocity'] and off['vel']==0;at+=F(str(off['time']));assert abs(at-F(n['onset_tick']+n['duration_tick']-s['origin_tick'],m.ticks_per_beat)*F(3,4))<F(1,10**9);count+=1
assert count==r['notes'];assert count+unsafe_count+short_count==sum(d['total_notes'] for d in r['inventories'])
cont=exits=0
for s in segments:
 ps=[n['pitch'] for n in s['notes']]
 for j in range(2,len(ps)-1):
  if len(set(ps[j-2:j+1]))==1:
   if ps[j+1]==ps[j]:cont+=1
   else:exits+=1
assert cont==r['repeat3_continue'] and exits==r['repeat3_exit']
out=dict(complete=True,independent_sweep_segmentation_matches=True,unchanged_notes_and_native_clocks_verified=count,excluded_overlap_notes=unsafe_count,excluded_short_run_notes=short_count,full_note_partition_accounted=True,repeat3_continuations=cont,repeat3_exits=exits,models_loaded=False,optimizer_updates=0,training_admitted=False)
(ROOT/'training/reports/rolla-v295-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
