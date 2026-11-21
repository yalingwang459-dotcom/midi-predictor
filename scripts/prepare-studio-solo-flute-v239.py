"""Source-only solo flute span review; historical observer hashes retained."""
import json,gzip,hashlib,sys,re,tarfile
from fractions import Fraction as Q
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.solo_observer_spans import solo_spans
from training.source_repeat_markers import code_mask
from training.midi_observation import midi_note_history,runtime_window_notes
from training.research_note_backend import prepare_history

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def block(text,name):
 masked=code_mask(text);match=re.search(r'\b'+name+r'\s*=',masked);assert match;start=masked.index('{',match.end());depth=1;i=start+1
 while depth:
  depth+=int(masked[i]=='{')-int(masked[i]=='}');i+=1
 return text[start:i]
def main():
 folder=ROOT/'training/research-archives/studio-solo-flute-v239';folder.mkdir(exist_ok=True);audit_path=ROOT/'training/reports/solo-expansion-v88-audit.json';audit=json.loads(audit_path.read_text());hashes=json.loads((ROOT/'training/reports/grace-events-v89-audit.json').read_text())['inputs_sha256'];specs=[]
 for slug,work,name,stream,var in [('cpe-wq132','BachCPE:Wq132-H562','Sonata_solo_flute_a_min-fl.ly','0','movA'),('quantz-capricio','QuantzJJ:Capricio:Gieddes-I17-mu6310.0860','Capricio.ly','0',None)]:
  source=ROOT/'training/source-candidates'/slug/name;events=source.parent/'notation-events-quarantined.json';old=next(x for x in audit['sources'] if x['canonical_work']==work);assert sha(source)==old['source_sha256'];assert sha(events)==hashes[str(events.relative_to(ROOT))];text=source.read_text();music=block(text,var) if var else text;assert not re.search(r'\\(?:repeat|alternative|dalSegno|daCapo)\b',code_mask(music));assert ('for solo flute' in text if var else 'mutopiainstrument = "Flute"' in text);specs.append(dict(slug=slug,work=work,source=str(source.relative_to(ROOT)),source_sha256=sha(source),observer_file=str(events.relative_to(ROOT)),observer_sha256=sha(events),selected_stream=stream,source_variable=var,license=old['source_edition_license'],source_repository=old['source_repository'],source_revision=old['source_revision'],source_path=old['source_path']))
 pp=ROOT/'training/reports/studio-solo-flute-v239-protocol.json';p=dict(date='2026-11-21',sources=specs,prior_audit_sha256=sha(audit_path),reader_sha256=sha(ROOT/'training/solo_observer_spans.py'),minimum_notes=17,design='Historical verified compiler observations of explicitly solo flute sources, NOTnew blind material. CPEselect movA/stream0only; movB/movCwhole work kept same group but excluded from this pass due source repeat-route boundaries not exported. QuantzCapricio stream0has no source repeat command. Preserve every raw event and original notation-event/attack index. Grace/tie/bar/invalid timing/overlap/meter-phase inconsistencies break spans; nonattack slur/articulation metadata and rests do not invent attacks. Never skip a grace to train preceding-to-following main-note transition. Source quarter labels and known first bar phase preserved; no teacher/model calls or source replacements.',rights='CPEBY-SA2.5andQuantzBY-SA3.0retain source headers/attribution. Research candidate preparation only, not Public Domain/CC0or commercially cleared weights.',models_loaded=False,optimizer_updates=0,training_admitted=False)
 if pp.exists():assert json.loads(pp.read_text())==p
 else:pp.write_text(json.dumps(p,indent=2)+'\n')
 candidates=[];results=[];parity=0
 for spec in specs:
  source=json.loads((ROOT/spec['observer_file']).read_text());assert source['canonical_work']==spec['work'];events=source['streams'][spec['selected_stream']];assert not any(e['kind']=='tie' for e in events),'Tie-bearing streams require separate attack-identity validation';read=solo_spans(events,17);summ=dict(**spec,raw_events=len(events),raw_attacks=sum(e['kind']=='note' for e in events),excluded_short_spans=read['discarded'],spans=len(read['spans']))
  for si,span in enumerate(read['spans']):
   meter=list(span[0]['meter']);origin=span[0]['onset']-span[0]['phase'];notes=[dict(pitch=e['pitch'],start_beat=float(e['onset']-origin),duration_beats=float(e['onset']-origin+e['duration'])-float(e['onset']-origin),velocity=80) for e in span];targets=[]
   for i,(a,b) in enumerate(zip(span,span[1:])):
    assert b['source_attack_index']==a['source_attack_index']+1
    targets.append(dict(source_current_index=i,source_target_index=i+1,original_current_attack_index=a['source_attack_index'],original_target_attack_index=b['source_attack_index'],pitch=b['pitch'],pitch_interval=b['pitch']-a['pitch'],role='note_attack',duration_quarters=str(b['duration']),onset_delta_quarters=str(b['onset']-a['onset']),silence_quarters=str(b['onset']-a['onset']-a['duration'])))
   for i in (3,len(targets)-1):
    window,_=runtime_window_notes(notes,i,16,meter);payload=dict(project=dict(version=1,tempo=80,numerator=meter[0],denominator=meter[1],tracks=[dict(id='lead',role='melody',instrument='piano',notes=window)]),selected_track_id='lead');assert prepare_history(payload)[3]==midi_note_history(window,meter);parity+=1
   candidates.append(dict(line=spec['slug']+':stream'+spec['selected_stream']+':span'+str(si),work=spec['work'],group=spec['work'],split='train_candidate',domain='explicitly_unaccompanied_solo_flute_source_span_NOT_aesthetic_certification',source_edition_license=spec['license'],source_observer_sha256=spec['observer_sha256'],source_event_indices=[e['source_event_index'] for e in span],source_attack_indices=[e['source_attack_index'] for e in span],source_stream=spec['selected_stream'],source_slug=spec['slug'],source_origin=str(origin),meter=meter,notes=notes,history=midi_note_history(notes,meter),targets=targets,training_ready=False))
  summ['targets']=sum(len(l['targets']) for l in candidates if l['work']==spec['work']);results.append(summ)
 cp=folder/'candidates.json.gz';cp.write_bytes(gzip.compress(json.dumps(candidates,separators=(',',':')).encode(),mtime=0));archive=folder/'source-observer-evidence.tar.gz'
 with tarfile.open(archive,'w:gz') as tar:
  tar.add(pp,arcname=pp.name)
  for spec in specs:
   for field in ('source','observer_file'):tar.add(ROOT/spec[field],arcname=spec[field])
  tar.add(audit_path,arcname=str(audit_path.relative_to(ROOT)));tar.add(ROOT/'training/reports/grace-events-v89-audit.json',arcname='training/reports/grace-events-v89-audit.json')
 report=dict(complete=True,protocol_sha256=sha(pp),candidate_sha256=sha(cp),source_archive_sha256=sha(archive),sources=results,spans=len(candidates),works=len({l['work'] for l in candidates}),targets=sum(len(l['targets']) for l in candidates),runtime_parity_checks=parity,models_loaded=False,optimizer_updates=0,training_admitted=False,fresh_blind_certified=False,music_quality_verified=False);(ROOT/'training/reports/studio-solo-flute-v239.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='sources'},indent=2))
if __name__=='__main__':main()
