"""Exact-quarter MusicXML part candidates; fixed v233work split, no MIDI-writer dependency."""
import gzip,json,sys,tarfile,warnings,hashlib
from fractions import Fraction as Q
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from music21 import converter,repeat,meter,chord
from training.midi_observation import midi_note_history,runtime_window_notes
from training.research_note_backend import prepare_history

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 prior=ROOT/'training/reports/studio-quartets-v233-protocol.json';specs=json.loads(prior.read_text())['scores'];folder=ROOT/'training/research-archives/studio-score-parts-v234';folder.mkdir(exist_ok=True);pp=ROOT/'training/reports/studio-score-parts-v234-protocol.json';protocol=dict(date='2026-11-21',roster_protocol_sha256=sha(prior),sources_archive_sha256=sha(ROOT/'training/research-archives/studio-quartets-v233/source-and-conversion-evidence.tar.gz'),scores=specs,license='CC0-1.0',reader='music21 9.7.1',policy='Independent MusicXML part extraction, same frozen16work cohort/split, no score substitutions after v233failure. Each complete named part of first selected movement only. Source Expander.isExpandable None means no repeats and original order; True uses source repeat expansion; False excludes whole part. Merge source ties with stripTies; reject unresolved ties, grace, chords and overlapping notes, <64targets or actual meter VALUEchanges. Preserve redundant unchanged meter events in provenance, do not claim full MIDI importer compatibility. Source fractional quarter labels, MIDI-like float rectangles via end-minus-start and backend window parity. No960PPQquantization or inference rules. This changes extraction contract explicitly; cannot be compared to v233as a model improvement.',limits='Quartet parts are not solo-melody annotations. Original library used by earlier models; no fresh-blind claim. Candidates only, no training admission or model/vocabulary queries; old reserved groups unchanged.',optimizer_updates=0,models_loaded=False)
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
     assert not any(n.duration.isGrace for n in original.recurse().notes),'Source grace: whole part excluded';assert not any(isinstance(n,chord.Chord) for n in original.recurse().notes),'Source chords: whole part excluded'
     expandable=repeat.Expander(original).isExpandable();assert expandable is not False,'Invalid source repeats';expanded=original.expandRepeats() if expandable else original;merged=expanded.stripTies(inPlace=False,matchByPitch=True);events=[];signatures=[]
     for ts in merged.recurse().getElementsByClass(meter.TimeSignature):signatures.append(dict(onset=str(Q(ts.getOffsetInHierarchy(merged))),numerator=ts.numerator,denominator=ts.denominator))
     assert signatures,'Missing explicit source meter';values={(x['numerator'],x['denominator']) for x in signatures};assert len(values)==1,'Source meter changes: whole part excluded';m=list(next(iter(values)))
     for n in merged.recurse().notes:
      assert not n.duration.isGrace and not isinstance(n,chord.Chord),'Unsupported performed note';assert n.tie is None,'Unresolved source tie';pitch=n.pitch.midi;assert pitch==int(pitch) and 0<=pitch<=127;start=Q(n.getOffsetInHierarchy(merged));duration=Q(n.duration.quarterLength);assert duration>0 and start>=0;events.append(dict(pitch=int(pitch),start=start,duration=duration))
     events.sort(key=lambda n:(n['start'],n['pitch']));assert len(events)>=65,'Fewer64successors';assert all(b['start']>=a['start']+a['duration'] for a,b in zip(events,events[1:])),'Overlapping source notes: whole part excluded'
     notes=[dict(pitch=n['pitch'],start_beat=float(n['start']),duration_beats=float(n['start']+n['duration'])-float(n['start']),velocity=80) for n in events];targets=[]
     for i,(a,b) in enumerate(zip(events,events[1:])):targets.append(dict(source_current_index=i,source_target_index=i+1,pitch=b['pitch'],pitch_interval=b['pitch']-a['pitch'],role='note_attack',duration_quarters=str(b['duration']),onset_delta_quarters=str(b['start']-a['start']),silence_quarters=str(max(Q(0),b['start']-a['start']-a['duration']))))
     for i in (3,len(targets)-1):
      window,_=runtime_window_notes(notes,i,16,m);payload=dict(project=dict(version=1,tempo=80,numerator=m[0],denominator=m[1],tracks=[dict(id='lead',role='melody',instrument='piano',notes=window)]),selected_track_id='lead');assert prepare_history(payload)[3]==midi_note_history(window,m)
     rows.append(dict(line=spec['group']+':sq'+spec['id']+':part'+str(pi),work=spec['group'],group=spec['group'],split=spec['split'],domain='complete_named_quartet_part_NOT_solo_gold',source_edition_license='CC0-1.0',source_score_sha256=sha(path),source_part_index=pi,source_time_signatures=signatures,repeat_expansion=bool(expandable),meter=m,notes=notes,source_rational_events=[dict(pitch=n['pitch'],onset=str(n['start']),duration=str(n['duration'])) for n in events],history=midi_note_history(notes,m),targets=targets,training_ready=False));part.update(eligible=True,notes=len(notes),targets=len(targets),repeat_expansion=bool(expandable))
    except Exception as e:part['reason']=type(e).__name__+': '+str(e)
    item['parts'].append(part)
  except Exception as e:item['reason']=type(e).__name__+': '+str(e)
  results.append(item);print(spec['id'],'eligible',sum(x['eligible'] for x in item['parts']),item.get('reason',''),flush=True)
 cp=folder/'candidates.json.gz';cp.write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0));report=dict(complete=True,protocol_sha256=sha(pp),candidate_sha256=sha(cp),results=results,by_split={s:dict(lines=sum(r['split']==s for r in rows),works=len({r['group'] for r in rows if r['split']==s}),targets=sum(len(r['targets']) for r in rows if r['split']==s)) for s in ['train_candidate','reserved_candidate']},models_loaded=False,optimizer_updates=0,training_admitted=False,fresh_blind_certified=False,music_quality_verified=False);(ROOT/'training/reports/studio-score-parts-v234.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report['by_split']),flush=True)
if __name__=='__main__':main()
