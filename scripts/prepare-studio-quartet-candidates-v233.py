"""Pinned CC0 quartet-part candidates, whole work split; no training/model inference."""
import csv,io,json,gzip,tarfile,sys,warnings,hashlib
from pathlib import Path
from fractions import Fraction as Q
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.openscore import remote,COMMIT,REPO
from training.score_midi import score_to_midi
from training.midi_data import read_midi
from training.midi_observation import midi_note_history,runtime_window_notes
from training.research_note_backend import prepare_history
from music21 import converter

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(b):return hashlib.sha256(b).hexdigest()
def main():
 folder=ROOT/'training/research-archives/studio-quartets-v233';src=ROOT/'training/source-candidates/studio-quartets-v233';run=ROOT/'training/runs/studio-quartets-v233'
 for p in (folder,src,run):p.mkdir(exist_ok=True)
 license=remote('LICENSE.txt',100000);assert b'CC0 1.0 Universal' in license;metadata=remote('data/scores.tsv',2000000);(src/'LICENSE.txt').write_bytes(license);(src/'scores.tsv').write_bytes(metadata);groups={}
 for r in sorted(csv.DictReader(io.StringIO(metadata.decode()),delimiter='\t'),key=lambda r:int(r['id'])):groups.setdefault(r['path'],r)
 chosen=sorted(groups.values(),key=lambda r:digest(r['path'].encode()))[:16];assert len(chosen)==16
 specs=[dict(id=r['id'],group='OpenScore:StringQuartets:'+r['path'],source='scores/'+r['path']+'/sq'+r['id']+'.mxl',split='train_candidate' if i<12 else 'reserved_candidate') for i,r in enumerate(chosen)]
 pp=ROOT/'training/reports/studio-quartets-v233-protocol.json';protocol=dict(date='2026-11-21',repository=REPO,revision=COMMIT,license='CC0-1.0',license_sha256=digest(license),metadata_sha256=digest(metadata),scores=specs,selection='Same stable path hash ranking used by historical openscore.py, first16whole works; first12TRAINcandidate, next4reserved. First score-id movement perwork. Old legacy quartet models used this library, possibly these same works: NOT newly blind. Every movement, edition, staff and transposition of same work stays same group. Roster fixed before parsing or model results; no replacements for failed parts.',eligibility='Complete original named part of chosen movement only. Expand original repeats through existing checked navigation writer, merge ties by source voice/pitch. Exclude complete part for any original grace notes, nonmonophony, fewer64successors, or nonzero-tick meter event. No highest-note extraction, crop, deleted chords or invented targets. Quartet voices are NOT solo-melody gold. Existing writer emits960PPQ rounded source timings; this quantization is explicit, not exact symbolic-time certification.',budget_bytes=20000000,models_loaded=False,optimizer_updates=0,training_admitted=False)
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 candidates=[];results=[];used=0
 for spec in specs:
  path=src/('sq'+spec['id']+'.mxl');item=dict(**spec,parts=[],conversion_ok=False)
  try:
   if not path.exists():path.write_bytes(remote(spec['source'],min(5000000,20000000-used)))
   used+=path.stat().st_size;assert used<=20000000;item.update(source_file=str(path.relative_to(ROOT)),source_sha256=sha(path));midi=run/('sq'+spec['id']+'.mid')
   with warnings.catch_warnings():warnings.simplefilter('ignore');score=converter.parse(str(path.resolve()),forceSource=True)
   assert len(score.parts)==4;grace=[sum(bool(n.duration.isGrace) for n in part.recurse().notes) for part in score.parts];conversion=score_to_midi(score,midi,expand_repeats=True);song=read_midi(midi);assert len(song['tracks'])==4;assert conversion['grace_notes_skipped']==sum(grace);item.update(conversion_ok=True,midi=str(midi.relative_to(ROOT)),midi_sha256=sha(midi),conversion=conversion)
   meter_changes=[(t,v) for t,v in song['meters'] if t>1e-8];meter=list(song['meters'][-1][1]);
   for index,track in enumerate(song['tracks']):
    part=dict(index=index,name=track['name'],eligible=False,grace_notes=grace[index])
    try:
     assert not grace[index],'Source grace notes unsupported: exclude complete part';assert not meter_changes,'Meter changes unsupported: exclude complete part';notes=track['notes'];assert len(notes)>=65,'Fewer than64successors';assert all(b['start_beat']>=a['start_beat']+a['duration_beats']-1e-8 for a,b in zip(notes,notes[1:])),'Polyphonic/overlapping complete part'
     for n in notes:assert 0<=n['pitch']<=127 and n['duration_beats']>0
     targets=[]
     for i,(a,b) in enumerate(zip(notes,notes[1:])):
      # Labels from exported MIDI ticks, with explicit960PPQresolution.
      starta=round(a['start_beat']*960);startb=round(b['start_beat']*960);enda=round((a['start_beat']+a['duration_beats'])*960);endb=round((b['start_beat']+b['duration_beats'])*960)
      targets.append(dict(source_current_index=i,source_target_index=i+1,pitch=b['pitch'],pitch_interval=b['pitch']-a['pitch'],role='note_attack',duration_quarters=str(Q(endb-startb,960)),onset_delta_quarters=str(Q(startb-starta,960)),silence_quarters=str(Q(max(0,startb-enda),960))))
     for i in (3,len(targets)-1):
      window,_=runtime_window_notes(notes,i,16,meter);payload=dict(project=dict(version=1,tempo=80,numerator=meter[0],denominator=meter[1],tracks=[dict(id='lead',role='melody',instrument='piano',notes=window)]),selected_track_id='lead');assert prepare_history(payload)[3]==midi_note_history(window,meter)
     candidates.append(dict(line=spec['group']+':sq'+spec['id']+':part'+str(index),work=spec['group'],group=spec['group'],split=spec['split'],domain='complete_named_quartet_part_NOT_solo_melody_annotation',source_edition_license='CC0-1.0',meter=meter,source_MIDI_sha256=sha(midi),source_part_index=index,notes=notes,history=midi_note_history(notes,meter),targets=targets,training_ready=False));part.update(eligible=True,notes=len(notes),targets=len(targets))
    except (ValueError,AssertionError) as e:part['reason']=str(e)
    item['parts'].append(part)
  except Exception as e:item['reason']=type(e).__name__+': '+str(e)
  results.append(item);print(spec['id'],spec['split'],'eligible',sum(x['eligible'] for x in item['parts']),item.get('reason',''),flush=True)
 cp=folder/'candidates.json.gz';cp.write_bytes(gzip.compress(json.dumps(candidates,separators=(',',':')).encode(),mtime=0));archive=folder/'source-and-conversion-evidence.tar.gz'
 with tarfile.open(archive,'w:gz') as tar:
  for base in (src,run):
   for path in sorted(base.rglob('*')):
    if path.is_file():tar.add(path,arcname=str(path.relative_to(ROOT)))
  tar.add(pp,arcname=pp.name)
 out=dict(complete=True,protocol_sha256=sha(pp),results=results,candidate_sha256=sha(cp),archive_sha256=sha(archive),source_download_bytes=used,eligible_by_split={s:dict(lines=sum(x['split']==s for x in candidates),works=len({x['group'] for x in candidates if x['split']==s}),targets=sum(len(x['targets']) for x in candidates if x['split']==s)) for s in ['train_candidate','reserved_candidate']},models_loaded=False,optimizer_updates=0,training_admitted=False,music_quality_verified=False,fresh_blind_certified=False);(ROOT/'training/reports/studio-quartets-v233.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out['eligible_by_split']),flush=True)
if __name__=='__main__':main()
