"""Exact-quarter MusicXML part candidates; fixed v233work split, no MIDI-writer dependency."""
import gzip,json,sys,tarfile,warnings,hashlib
from fractions import Fraction as Q
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from music21 import converter,repeat,meter,chord
from training.rational_score_part import read_part
from training.midi_observation import midi_note_history,runtime_window_notes
from training.research_note_backend import prepare_history

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 prior=ROOT/'training/reports/studio-quartets-v233-protocol.json';specs=json.loads(prior.read_text())['scores'];folder=ROOT/'training/research-archives/studio-score-parts-v235';folder.mkdir(exist_ok=True);pp=ROOT/'training/reports/studio-score-parts-v235-protocol.json';protocol=dict(date='2026-11-21',roster_protocol_sha256=sha(prior),sources_archive_sha256=sha(ROOT/'training/research-archives/studio-quartets-v233/source-and-conversion-evidence.tar.gz'),scores=specs,license='CC0-1.0',reader='music21 9.7.1parse plus rational source-measure reader; no full musical-stream copying',policy='Same frozen v23316work roster and split. Parse original named MusicXML parts; original repeats via note-free source-navigation skeleton, original no-repeat measure order if no navigation marks. Merge contiguous source ties by voice/pitch with exact quarter fractions. Reject full part for grace/chord/overlap/unresolved ties/<64successors or actual meter value changes. Preserve source measure navigation, pickup padding and unchanged meter annotations in provenance. No full-stream copy, pitch selection,960PPQrounding, note deletion or performance labels. Model inputs are MIDI-like user rectangles; backend window parity does NOTcertify full native MIDI import. v233writer failed; v234full-stream-copy attempt interrupted for excessive preprocessing cost. No model failure threshold changed or source replacements.',limits='Quartet parts are not solo-melody annotations. Original library used by earlier models; no fresh-blind claim. Candidates only, no training admission or model/vocabulary queries; old reserved groups unchanged.',optimizer_updates=0,models_loaded=False)
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 rows=[];results=[]
 for spec in specs:
  path=ROOT/'training/source-candidates/studio-quartets-v233'/('sq'+spec['id']+'.mxl');item=dict(**spec,source_sha256=sha(path),parts=[])
  try:
   with warnings.catch_warnings():warnings.simplefilter('ignore');score=converter.parse(str(path.resolve()),forceSource=True)
   assert len(score.parts)==4,'Not four original parts'
   for pi,original in enumerate(score.parts):
    part=dict(index=pi,name=original.partName,eligible=False)
    try:
     read=read_part(original);events=[dict(pitch=n['pitch'],start=n['onset'],duration=n['duration']) for n in read['events']];signatures=read['source_time_signatures'];m=read['meter'];expandable=read['navigation_plan']!=list(range(len(read['navigation_plan'])));assert len(events)>=65,'Fewer64successors'
     notes=[dict(pitch=n['pitch'],start_beat=float(n['start']),duration_beats=float(n['start']+n['duration'])-float(n['start']),velocity=80) for n in events];targets=[]
     for i,(a,b) in enumerate(zip(events,events[1:])):targets.append(dict(source_current_index=i,source_target_index=i+1,pitch=b['pitch'],pitch_interval=b['pitch']-a['pitch'],role='note_attack',duration_quarters=str(b['duration']),onset_delta_quarters=str(b['start']-a['start']),silence_quarters=str(max(Q(0),b['start']-a['start']-a['duration']))))
     for i in (3,len(targets)-1):
      window,_=runtime_window_notes(notes,i,16,m);payload=dict(project=dict(version=1,tempo=80,numerator=m[0],denominator=m[1],tracks=[dict(id='lead',role='melody',instrument='piano',notes=window)]),selected_track_id='lead');assert prepare_history(payload)[3]==midi_note_history(window,m)
     rows.append(dict(line=spec['group']+':sq'+spec['id']+':part'+str(pi),work=spec['group'],group=spec['group'],split=spec['split'],domain='complete_named_quartet_part_NOT_solo_gold',source_edition_license='CC0-1.0',source_score_sha256=sha(path),source_part_index=pi,source_time_signatures=signatures,source_navigation_plan=read['navigation_plan'],source_pickup_padding=read['pickup_padding'],repeat_expansion=bool(expandable),meter=m,notes=notes,source_rational_events=[dict(pitch=n['pitch'],onset=str(n['start']),duration=str(n['duration'])) for n in events],history=midi_note_history(notes,m),targets=targets,training_ready=False));part.update(eligible=True,notes=len(notes),targets=len(targets),repeat_expansion=bool(expandable))
    except Exception as e:part['reason']=type(e).__name__+': '+str(e)
    item['parts'].append(part)
  except Exception as e:item['reason']=type(e).__name__+': '+str(e)
  results.append(item);print(spec['id'],'eligible',sum(x['eligible'] for x in item['parts']),item.get('reason',''),flush=True)
 cp=folder/'candidates.json.gz';cp.write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0));report=dict(complete=True,protocol_sha256=sha(pp),candidate_sha256=sha(cp),results=results,by_split={s:dict(lines=sum(r['split']==s for r in rows),works=len({r['group'] for r in rows if r['split']==s}),targets=sum(len(r['targets']) for r in rows if r['split']==s)) for s in ['train_candidate','reserved_candidate']},models_loaded=False,optimizer_updates=0,training_admitted=False,fresh_blind_certified=False,music_quality_verified=False);(ROOT/'training/reports/studio-score-parts-v235.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report['by_split']),flush=True)
if __name__=='__main__':main()
