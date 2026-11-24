"""Independent source archive, performance events, successor and coverage checks."""
import json,gzip,io,tarfile,sys,hashlib
from pathlib import Path
from fractions import Fraction as Q
import mido
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha
from training.midi_observation import midi_note_history,runtime_window_notes
from training.research_note_backend import prepare_history

def observed(blob):
 m=mido.MidiFile(file=io.BytesIO(blob));active={};notes=[];tick=0
 for e in mido.merge_tracks(m.tracks):
  tick+=e.time
  if e.type=='note_on' and e.velocity:
   key=(e.channel,e.note);assert key not in active;active[key]=(tick,e.velocity)
  elif e.type=='note_off' or e.type=='note_on' and not e.velocity:
   onset,velocity=active.pop((e.channel,e.note));assert tick>onset;notes.append((onset,tick-onset,e.note,velocity,e.channel))
 assert not active;notes.sort();assert len({n[4] for n in notes})==1
 assert all(b[0]>=a[0]+a[1] for a,b in zip(notes,notes[1:]));return m.ticks_per_beat,notes

def sequence(blob):
 m=mido.MidiFile(file=io.BytesIO(blob));return m.ticks_per_beat,[[e.dict() for e in t] for t in m.tracks]
def main():
 a=json.loads((ROOT/'training/reports/studio-clarinet-v249.json').read_text());b=json.loads((ROOT/'training/reports/studio-clarinet-v250.json').read_text());folders=[ROOT/'training/research-archives'/f'studio-clarinet-v{n}' for n in (249,250)]
 for n,r,folder in zip((249,250),(a,b),folders):
  assert sha(ROOT/f'training/reports/studio-clarinet-v{n}-protocol.json')==r['protocol_sha256'];assert sha(folder/'candidates.json.gz')==r['candidate_sha256'];assert sha(folder/'source-and-compiler-evidence.tar.gz')==r['archive_sha256'];assert r['models_loaded']==False and r['optimizer_updates']==0 and not r['training_admitted']
 lines=json.loads(gzip.decompress((folders[1]/'candidates.json.gz').read_bytes()));assert len(lines)==5 and len({l['group'] for l in lines})==1;targets=parity=0;covered=[]
 with tarfile.open(folders[0]/'source-and-compiler-evidence.tar.gz') as original,tarfile.open(folders[1]/'source-and-compiler-evidence.tar.gz') as compatible:
  archived=compatible.extractfile('v249-original-evidence.tar.gz').read();assert hashlib.sha256(archived).hexdigest()==a['archive_sha256']
  for spec in a['sources']:
   raw=original.extractfile(spec['original_path']).read();assert hashlib.sha256(raw).hexdigest()==spec['source_sha256'];text=raw.decode();assert 'copyright = "Public Domain"' in text and 'placed in the public domain by the typesetter' in text and 'mutopiainstrument = "Clarinet"' in text
  for repair in b['compatible_sources']:
   stem=next(l['line'] for l in lines if l['source_title']==repair['title']);before=f'training/runs/studio-clarinet-v249/{stem}/baseline.midi';after=f'training/runs/studio-clarinet-v250/{stem}/compatible.midi';raw=original.extractfile(before).read();fixed=compatible.extractfile(after).read();assert hashlib.sha256(raw).hexdigest()==repair['original_MIDI_sha256'];assert hashlib.sha256(fixed).hexdigest()==repair['compatible_MIDI_sha256'];assert sequence(raw)==sequence(fixed)
  for l in lines:
   archive=compatible if 'studio-clarinet-v250' in l['source_MIDI_path'] else original;blob=archive.extractfile(l['source_MIDI_path']).read();assert hashlib.sha256(blob).hexdigest()==l['source_MIDI_sha256'];tpb,raw=observed(blob);assert len(raw)==len(l['notes'])==len(l['targets'])+1;assert l['history']==midi_note_history(l['notes'],l['meter']);assert not l['training_ready'];assert l['split']=='quarantined_training_candidate_NOT_admitted'
   for i,(row,n) in enumerate(zip(raw,l['notes'])):
    onset,duration,pitch,velocity,_=row;assert n==dict(pitch=pitch,start_beat=onset/tpb,duration_beats=(onset+duration)/tpb-onset/tpb,velocity=velocity)
    if i==len(raw)-1:continue
    nxt=raw[i+1];t=l['targets'][i];assert t['source_current_index']==i and t['source_target_index']==i+1;assert t['pitch']==nxt[2] and t['pitch_interval']==nxt[2]-pitch;assert Q(t['duration_quarters'])==Q(nxt[1],tpb);assert Q(t['onset_delta_quarters'])==Q(nxt[0]-onset,tpb);assert Q(t['silence_quarters'])==Q(nxt[0]-onset-duration,tpb);assert Q(t['silence_quarters'])>=0;targets+=1
   pitches=[n[2] for n in raw];stats=next(c for c in b['coverage'] if c['line']==l['line']);rep={}
   for length in (2,3,4,8):
    exits=cont=0
    for end in range(length,len(pitches)):
     prior=pitches[end-length:end]
     if all(p==prior[0] for p in prior):
      if pitches[end]==prior[0]:cont+=1
      else:exits+=1
    rep[str(length)]=dict(exit=exits,continue_=cont)
   assert rep==stats['repeat_contexts'];assert stats['repeat_exit']==rep['4']['exit'] and stats['repeat_continue']==rep['4']['continue_'];assert stats['immediate_repeat_targets']==sum(x==y for x,y in zip(pitches,pitches[1:]));de=dc=0
   for i in range(3,len(pitches)-1):
    ds=[pitches[j+1]-pitches[j] for j in range(i-3,i)];next_delta=pitches[i+1]-pitches[i]
    if all(x>0 for x in ds) or all(x<0 for x in ds):
     if next_delta*ds[0]>0:dc+=1
     else:de+=1
   assert (de,dc)==(stats['direction_exit'],stats['direction_continue']);covered.append(stats)
   for i in (0,3,len(raw)-2):
    for length in (1,4,16,32):
     window,_=runtime_window_notes(l['notes'],i,length,l['meter']);payload=dict(project=dict(version=1,tempo=80,numerator=l['meter'][0],denominator=l['meter'][1],tracks=[dict(id='lead',role='melody',instrument='piano',notes=window)]),selected_track_id='lead');assert prepare_history(payload)[3]==midi_note_history(window,l['meter']);parity+=1
 keys=('targets','immediate_repeat_targets','repeat_exit','repeat_continue','direction_exit','direction_continue');assert {k:sum(x[k] for x in covered) for k in keys}==b['counts'];assert targets==b['counts']['targets']==3568;assert not b['repeat_coverage_requirement_met'];assert not b['exact_whole_span_collisions']
 # Independent precomputed rational sequence hashes, one tuple per existing line.
 def token(l):return tuple((t['pitch_interval'],Q(t['duration_quarters']),Q(t['onset_delta_quarters']),Q(t['silence_quarters'])) for t in l['targets'])
 total=0
 for spec in b['collision_inputs']:
  path=ROOT/'training/research-archives'/spec['archive']/'candidates.json.gz';assert sha(path)==spec['sha256'];existing=json.loads(gzip.decompress(path.read_bytes()));assert len(existing)==spec['lines'];tokens={token(x) for x in existing};assert all(token(l) not in tokens for l in lines);total+=len(existing)*len(lines)
 assert total==b['exact_whole_span_pairs_checked'];out=dict(complete=True,parent_report_sha256=sha(ROOT/'training/reports/studio-clarinet-v249.json'),final_report_sha256=sha(ROOT/'training/reports/studio-clarinet-v250.json'),original_sources_PD_declarations_and_archives_verified=5,visual_compatibility_MIDI_identity_pairs=2,source_MIDI_attacks_verified=targets+5,adjacent_targets_independently_verified=targets,runtime_parity_checks=parity,exact_whole_span_pairs_checked=total,short_repeat_counts_independently_verified=True,four_same_note_exit_targets=0,four_same_note_continuation_targets=0,models_loaded=False,optimizer_updates=0,training_admitted=False,music_quality_verified=False,installed=False,promoted=False);(ROOT/'training/reports/studio-clarinet-v249-v250-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
