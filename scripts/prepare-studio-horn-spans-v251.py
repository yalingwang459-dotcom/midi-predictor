"""Recover previously TRAIN-exposed horn sources for current ordinary MIDI task."""
import json,gzip,sys,tarfile
from pathlib import Path
from fractions import Fraction as Q
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha
from training.solo_observer_spans import solo_spans
from training.midi_observation import midi_note_history
from training.source_pattern_transitions import transition_kind

def main():
 existing=ROOT/'training/reports/studio-horn-spans-v251.json'
 if existing.exists() and json.loads(existing.read_text()).get('complete'):
  r=json.loads(existing.read_text());folder=ROOT/'training/research-archives/studio-horn-spans-v251';assert sha(folder/'candidates.json.gz')==r['candidate_sha256'] and sha(folder/'source-observer-evidence.tar.gz')==r['archive_sha256'];print('Already complete;0new sources/updates');return
 folder=ROOT/'training/research-archives/studio-horn-spans-v251';folder.mkdir(exist_ok=True);source=ROOT/'training/source-candidates/kopprasch-op6/notation-events-quarantined.json';data=json.loads(source.read_text());auditpath=ROOT/'training/reports/horn-studies-v105-audit.json';audit=json.loads(auditpath.read_text());verification=ROOT/'training/reports/horn-studies-v105-verification.json';prior=json.loads(verification.read_text());assert prior['all_checks_passed'];assert data['collection_group']==audit['collection_group'];assert data['source_edition_license']=='CC-BY-SA-3.0';pp=ROOT/'training/reports/studio-horn-spans-v251-protocol.json';p=dict(date='2026-11-24',original_audit_sha256=sha(auditpath),original_verification_sha256=sha(verification),observer_sha256=sha(source),group=data['collection_group'],minimum_notes=17,source_license=data['source_edition_license'],reader_sha256=sha(ROOT/'training/solo_observer_spans.py'),design='All34historically eligible whole Kopprasch Op6studies, one complete collection previously on TRAIN side, NOTfresh blind. Use current v239ordinary span reader; reject tie-bearing studies, cut at unsupported grace/bar/meter-phase/overlap boundaries, retain adjacent original attacks only; preserve notated duration and concert pitch (hornFwritten minus7). Do not replace written timing by articulated MIDI duration, join spans, invent successors/ENDlabels, relabel legitimate repeats or apply output caps. Source-only recovery and coverage review, no model calls.',limits='Technical solo horn studies, not aesthetic gold or broader independent composers. Existing historical v106/v118and other runs already exposed this collection and did not solve musicality. New interface preparation is not novel repertoire or a guarantee that expansion/replay cures loops. Original source termination omission remains separate, not diagnosed as sole cause.',models_loaded=False,optimizer_updates=0,training_admitted=False)
 if pp.exists():assert json.loads(pp.read_text())==p
 else:pp.write_text(json.dumps(p,indent=2)+'\n')
 lines=[];excluded=[]
 for number,s in data['studies'].items():
  if not s['eligible']:excluded.append(dict(study=number,reason='original whole-study eligibility failed'));continue
  events=s['concert_events'];assert len(events)==len(s['written_events'])
  for a,b in zip(s['written_events'],events):
   if a['kind']=='note':assert b['pitch_midi']==a['pitch_midi']-7
  if any(e['kind']=='tie' for e in events):excluded.append(dict(study=number,reason='tie-bearing stream not certified by current span reader'));continue
  for si,span in enumerate(solo_spans(events,17)['spans']):
   meter=list(span[0]['meter']);bar=Q(meter[0]*4,meter[1]);origin=span[0]['onset']-(span[0]['phase']%bar);notes=[dict(pitch=e['pitch'],start_beat=float(e['onset']-origin),duration_beats=float(e['onset']-origin+e['duration'])-float(e['onset']-origin),velocity=80) for e in span];targets=[]
   for i,(a,b) in enumerate(zip(span,span[1:])):
    assert b['source_attack_index']==a['source_attack_index']+1;targets.append(dict(source_current_index=i,source_target_index=i+1,pitch=b['pitch'],pitch_interval=b['pitch']-a['pitch'],role='note_attack',duration_quarters=str(b['duration']),onset_delta_quarters=str(b['onset']-a['onset']),silence_quarters=str(b['onset']-a['onset']-a['duration'])))
   lines.append(dict(line=f'kopprasch-{number}:span{si}',work=data['collection_group'],group=data['collection_group'],canonical_study=s['canonical_work'],study_number=number,span_index=si,split='train_candidate',domain='historically_TRAIN_exposed_technical_solo_horn_NOT_aesthetic_gold',source_edition_license=data['source_edition_license'],source_event_indices=[e['source_event_index'] for e in span],source_attack_indices=[e['source_attack_index'] for e in span],source_origin=str(origin),meter=meter,notes=notes,history=midi_note_history(notes,meter),targets=targets,training_ready=False))
 coverage={k:0 for k in ('direction_exit','direction_continue','repeat_exit','repeat_continue')};by_study={}
 for l in lines:
  ps=[n['pitch'] for n in l['notes']]
  for i in range(len(l['targets'])):
   k=transition_kind(ps,i)
   if k:coverage[k]+=1;by_study.setdefault(l['study_number'],{}).setdefault(k,0);by_study[l['study_number']][k]+=1
 cp=folder/'candidates.json.gz';cp.write_bytes(gzip.compress(json.dumps(lines,separators=(',',':')).encode(),mtime=0));archive=folder/'source-observer-evidence.tar.gz'
 with tarfile.open(archive,'w:gz') as f:
  for path in (source,auditpath,verification,pp):f.add(path,arcname=str(path.relative_to(ROOT)))
  for spec in audit['source_files']:
   path=ROOT/'training/source-candidates/kopprasch-op6/original'/Path(spec['source_path']).name;assert sha(path)==spec['sha256'];f.add(path,arcname=str(path.relative_to(ROOT)))
 out=dict(complete=True,protocol_sha256=sha(pp),candidate_sha256=sha(cp),archive_sha256=sha(archive),spans=len(lines),studies=len({l['study_number'] for l in lines}),collection_groups=1,targets=sum(len(l['targets']) for l in lines),coverage=coverage,coverage_by_study=by_study,excluded=excluded,models_loaded=False,optimizer_updates=0,training_admitted=False,installed=False,promoted=False);(ROOT/'training/reports/studio-horn-spans-v251.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k not in ('coverage_by_study','excluded')},indent=2))
if __name__=='__main__':main()
