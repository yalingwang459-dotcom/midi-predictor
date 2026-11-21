"""Fixed-work contiguous supported source spans, raw unsupported events retained."""
import gzip,json,hashlib,sys,warnings
from pathlib import Path
from fractions import Fraction as Q
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from music21 import converter
from training.contiguous_score_spans import supported_spans,serialize
from training.midi_observation import midi_note_history,runtime_window_notes
from training.research_note_backend import prepare_history

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 roster=ROOT/'training/reports/studio-quartets-v233-protocol.json';specs=json.loads(roster.read_text())['scores'];folder=ROOT/'training/research-archives/studio-spans-v236';folder.mkdir(exist_ok=True);pp=ROOT/'training/reports/studio-spans-v236-protocol.json';protocol=dict(date='2026-11-21',roster_sha256=sha(roster),scores=specs,reader_sha256=sha(ROOT/'training/contiguous_score_spans.py'),minimum_notes=17,source_archive_sha256=sha(ROOT/'training/research-archives/studio-quartets-v233/source-and-conversion-evidence.tar.gz'),design='Same frozen16work groups/split. Preserve ALLoriginal named-part note/chord/grace/tie events in raw source trace, source notation order only. Unsupported attacks, overlapping connected components, navigation/ending boundaries, meter changes and ambiguous measures split spans; never stitch around them or unfold an undocumented repeat. Retain maximal contiguous supported spans>=17notes, not selected by model output. Tied attacks excluded as whole boundaries, no inferred tie totals. Every target retains original adjacent attack indices and raw event positions. Normalize each span onset origin by its known first source bar phase, preserving all relative onset/rest/duration fractions. MIDI-like rectangles with default velocity80, backend window parity. This is a NEWspan extraction contract, not whole-part import or a repaired v235model result.',limits='Quartet parts not solo-melody annotations. Historical library exposure possible, not new blind. TRAINand reserved unchanged, source fidelity/duplicates audited before any training admission. No models/vocab/optimizer.',models_loaded=False,optimizer_updates=0,training_admitted=False)
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 lines=[];traces=[];results=[];parity=0
 for spec in specs:
  path=ROOT/'training/source-candidates/studio-quartets-v233'/('sq'+spec['id']+'.mxl');item=dict(**spec,source_sha256=sha(path),parts=[])
  try:
   with warnings.catch_warnings():warnings.simplefilter('ignore');score=converter.parse(str(path.resolve()),forceSource=True)
   assert len(score.parts)==4
   for pi,part in enumerate(score.parts):
    detail=dict(index=pi,name=part.partName)
    try:
     read=supported_spans(part,17);raw=read['raw_events'];positions={id(e):i for i,e in enumerate(raw)};trace_id=spec['id']+':'+str(pi);traces.append(dict(trace_id=trace_id,group=spec['group'],split=spec['split'],source_part_index=pi,source_sha256=sha(path),raw_events=[serialize(e) for e in raw],discarded_short_spans=read['discarded_short_spans']));detail.update(supported_spans=len(read['spans']),unsupported_kinds=dict(Counter(e['kind'] for e in raw if e['kind']!='note')),discarded_short_spans=len(read['discarded_short_spans']))
     for si,span in enumerate(read['spans']):
      meter=list(span[0]['meter']);origin=span[0]['onset']-span[0]['bar_phase'];notes=[dict(pitch=e['pitch'],start_beat=float(e['onset']-origin),duration_beats=float(e['onset']-origin+e['duration'])-float(e['onset']-origin),velocity=80) for e in span];targets=[]
      for i,(a,b) in enumerate(zip(span,span[1:])):
       assert b['source_attack_index']==a['source_attack_index']+1 and positions[id(b)]==positions[id(a)]+1
       targets.append(dict(source_current_index=i,source_target_index=i+1,original_current_attack_index=a['source_attack_index'],original_target_attack_index=b['source_attack_index'],pitch=b['pitch'],pitch_interval=b['pitch']-a['pitch'],role='note_attack',duration_quarters=str(b['duration']),onset_delta_quarters=str(b['onset']-a['onset']),silence_quarters=str(b['onset']-a['onset']-a['duration'])))
      for i in (3,len(targets)-1):
       window,_=runtime_window_notes(notes,i,16,meter);payload=dict(project=dict(version=1,tempo=80,numerator=meter[0],denominator=meter[1],tracks=[dict(id='lead',role='melody',instrument='piano',notes=window)]),selected_track_id='lead');assert prepare_history(payload)[3]==midi_note_history(window,meter);parity+=1
      lines.append(dict(line='quartet-span:'+trace_id+':'+str(si),work=spec['group'],group=spec['group'],split=spec['split'],domain='contiguous_notated_quartet_part_span_NOT_solo_gold',source_edition_license='CC0-1.0',trace_id=trace_id,source_raw_positions=[positions[id(e)] for e in span],source_attack_indices=[e['source_attack_index'] for e in span],source_origin=str(origin),source_first_bar_phase=str(span[0]['bar_phase']),meter=meter,notes=notes,history=midi_note_history(notes,meter),targets=targets,training_ready=False))
    except Exception as e:detail['reason']=type(e).__name__+': '+str(e)
    item['parts'].append(detail)
  except Exception as e:item['reason']=type(e).__name__+': '+str(e)
  results.append(item);print(spec['id'],sum(p.get('supported_spans',0) for p in item['parts']),'spans',item.get('reason',''),flush=True)
 cp=folder/'candidates.json.gz';tp=folder/'source-traces.json.gz'
 for path,obj in [(cp,lines),(tp,traces)]:path.write_bytes(gzip.compress(json.dumps(obj,separators=(',',':')).encode(),mtime=0))
 report=dict(complete=True,protocol_sha256=sha(pp),candidate_sha256=sha(cp),trace_sha256=sha(tp),results=results,by_split={s:dict(spans=sum(l['split']==s for l in lines),works=len({l['group'] for l in lines if l['split']==s}),targets=sum(len(l['targets']) for l in lines if l['split']==s)) for s in ['train_candidate','reserved_candidate']},runtime_parity_checks=parity,models_loaded=False,optimizer_updates=0,training_admitted=False,music_quality_verified=False,fresh_blind_certified=False);(ROOT/'training/reports/studio-spans-v236.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report['by_split']),flush=True)
if __name__=='__main__':main()
