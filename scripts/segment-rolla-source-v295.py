"""Separate finite segmentation contract; never overturn v294 whole-output rejection."""
import gzip,hashlib,io,json,tarfile
from pathlib import Path
from fractions import Fraction as F
import mido
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def raw_notes(raw):
 m=mido.MidiFile(file=io.BytesIO(raw));notes=[]
 for ti,track in enumerate(m.tracks):
  at=0;active={}
  for msg in track:
   at+=msg.time
   if msg.type=='note_on' and msg.velocity:
    key=msg.channel,msg.note;assert key not in active;active[key]=(at,msg.velocity)
   elif msg.type=='note_off' or (msg.type=='note_on' and not msg.velocity):
    start,vel=active.pop((msg.channel,msg.note));assert at>start;notes.append(dict(onset_tick=start,duration_tick=at-start,pitch=msg.note,velocity=vel,channel=msg.channel))
  assert not active
 notes.sort(key=lambda n:(n['onset_tick'],n['pitch']));assert len({n['channel'] for n in notes})==1 and notes[0]['channel']!=9
 return m.ticks_per_beat,notes

def main():
 parent=ROOT/'training/reports/rolla-v294-source.json';r=json.loads(parent.read_text());archive=ROOT/'training/research-archives/rolla-v294/source-compiler-midi-evidence.tar.gz';assert sha(archive)==r['archive_sha256'];protocol=dict(date='2026-11-26',parent_report_sha256=sha(parent),parent_archive_sha256=sha(archive),minimum_segment_notes=17,policy='New segmentation-only contract, NOT v294 whole-output acceptance. Mark BOTH entire notes unsafe for every positive-duration overlap, including any member of a simultaneous chord. Split source sequence at every unsafe note; no clipping, highest-note choice, gluing across removed notes or duration/timing repair. Keep every maximal safe run with at least17notes; short runs and unsafe notes inventoried. Natural source rests remain within a run. Segment target histories stop at boundaries; do not connect successive segments.',group_policy='Same whole-collection reserved groups asv294; no train/validation split by segment/part/movement. Duet single-note fragments, not complete unaccompanied solo gold.',selection='All16original part outputs, no model scoring or repeat-class selection.',training_admitted=False,optimizer_updates=0,models_loaded=False)
 (ROOT/'training/reports/rolla-v295-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');segments=[];inventories=[]
 with tarfile.open(archive) as tar:
  for output in r['outputs']:
   if 'midi_file' not in output:continue
   raw=tar.extractfile(output['midi_file']).read();assert hashlib.sha256(raw).hexdigest()==output['midi_sha256'];tpb,notes=raw_notes(raw);unsafe=set()
   for i,a in enumerate(notes):
    for j in range(i+1,len(notes)):
     b=notes[j]
     if b['onset_tick']>=a['onset_tick']+a['duration_tick']:break
     unsafe.update((i,j))
   runs=[];current=[]
   for i in range(len(notes)):
    if i in unsafe:
     if current:runs.append(current);current=[]
    else:current.append(i)
   if current:runs.append(current)
   retained=[indices for indices in runs if len(indices)>=17];key={k:output[k] for k in ('directory','part','movement','group')};inventories.append(dict(**key,midi_sha256=output['midi_sha256'],ticks_per_quarter=tpb,total_notes=len(notes),unsafe_indices=sorted(unsafe),short_runs=[ids for ids in runs if len(ids)<17],retained_runs=retained))
   for ids in retained:
    ns=[notes[i] for i in ids];origin=ns[0]['onset_tick'];events=[];clock=F(0)
    for n in ns:
     start=F(n['onset_tick']-origin,tpb)*F(3,4);end=F(n['onset_tick']+n['duration_tick']-origin,tpb)*F(3,4);events.extend([dict(inst=42,pitch=n['pitch'],vel=n['velocity'],time=float(start-clock)),dict(inst=42,pitch=n['pitch'],vel=0,time=float(end-start))]);clock=end
    segments.append(dict(segment=len(segments),**key,source_note_indices=ids,ticks_per_quarter=tpb,origin_tick=origin,notes=ns,native_events_at80bpm=events))
 folder=ROOT/'training/research-archives/rolla-v295';folder.mkdir(exist_ok=True);cp=folder/'segmented-candidates.json.gz';cp.write_bytes(gzip.compress(json.dumps(segments,separators=(',',':')).encode(),mtime=0));repeat_cont=repeat_exit=0
 for s in segments:
  ps=[n['pitch'] for n in s['notes']]
  for j in range(2,len(ps)-1):
   if len(set(ps[j-2:j+1]))==1:
    if ps[j+1]==ps[j]:repeat_cont+=1
    else:repeat_exit+=1
 out=dict(complete=True,segments=len(segments),notes=sum(len(s['notes']) for s in segments),causal_targets=sum(len(s['notes'])-3 for s in segments),repeat3_continue=repeat_cont,repeat3_exit=repeat_exit,candidate_sha256=sha(cp),inventories=inventories,scope=protocol['policy'],training_admitted=False,independent_final_holdout=False,optimizer_updates=0,models_loaded=False,installed=False)
 (ROOT/'training/reports/rolla-v295-segments.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='inventories'},indent=2))
if __name__=='__main__':main()
