"""Independent original-event adjacency, written clock, pitch and pool verification."""
import json,gzip,sys,tarfile,hashlib
from pathlib import Path
from fractions import Fraction as Q
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha
from training.midi_observation import midi_note_history,runtime_window_notes
from training.research_note_backend import prepare_history

def main():
 folder=ROOT/'training/research-archives/studio-horn-spans-v251';rp=ROOT/'training/reports/studio-horn-spans-v251.json';r=json.loads(rp.read_text());pp=ROOT/'training/reports/studio-horn-spans-v251-protocol.json';p=json.loads(pp.read_text());assert sha(pp)==r['protocol_sha256'];assert sha(folder/'candidates.json.gz')==r['candidate_sha256'];assert sha(folder/'source-observer-evidence.tar.gz')==r['archive_sha256'];observer=ROOT/'training/source-candidates/kopprasch-op6/notation-events-quarantined.json';assert sha(observer)==p['observer_sha256'];data=json.loads(observer.read_text());lines=json.loads(gzip.decompress((folder/'candidates.json.gz').read_bytes()));protected=json.loads((ROOT/'training/reports/studio-midi-task-v196.json').read_text())['protected_groups'];assert p['group'] not in protected;counts={k:0 for k in ('direction_exit','direction_continue','repeat_exit','repeat_continue')};total=parity=0;repeat_studies=set()
 with tarfile.open(folder/'source-observer-evidence.tar.gz') as archive:
  audit=json.loads((ROOT/'training/reports/horn-studies-v105-audit.json').read_text());assert sha(ROOT/'training/reports/horn-studies-v105-audit.json')==p['original_audit_sha256']
  for spec in audit['source_files']:
   path=Path('training/source-candidates/kopprasch-op6/original')/Path(spec['source_path']).name;blob=archive.extractfile(str(path)).read();assert hashlib.sha256(blob).hexdigest()==spec['sha256']
  assert b'Creative Commons Attribution-ShareAlike 3.0' in archive.extractfile('training/source-candidates/kopprasch-op6/original/kopprasch.ly').read()
 for l in lines:
  study=data['studies'][l['study_number']];assert study['eligible'];raw=study['concert_events'];assert not any(e['kind']=='tie' for e in raw);ids=l['source_event_indices'];attack_ids=[i for i,e in enumerate(raw) if e['kind']=='note'];selected=[raw[i] for i in ids];assert all(attack_ids.index(i)==ai for i,ai in zip(ids,l['source_attack_indices']));assert len(selected)==len(l['notes'])>=17;assert l['history']==midi_note_history(l['notes'],l['meter']);origin=Q(l['source_origin'])
  for i,e in enumerate(selected):
   assert e['kind']=='note' and not e['is_grace'] and Q(e['grace_offset_quarters'])==0;assert study['written_events'][ids[i]]['pitch_midi']-7==e['pitch_midi'];n=l['notes'][i];assert n['pitch']==e['pitch_midi'];bar=Q(l['meter'][0]*4,l['meter'][1]);assert abs(float(Q(str(n['start_beat']))%bar)-float(Q(e['bar_position_quarters'])%bar))<1e-8;assert n['start_beat']==float(Q(e['onset_quarters'])-origin);assert abs(n['duration_beats']-float(Q(e['duration_quarters'])))<1e-9
   if i+1==len(selected):continue
   nxt=selected[i+1];assert l['source_attack_indices'][i+1]==l['source_attack_indices'][i]+1;assert not any(x['kind'] in ('bar','tie') or x['kind'] not in ('rest','skip','multirest','slur','articulation') for x in raw[ids[i]+1:ids[i+1]]);t=l['targets'][i];assert t['pitch']==nxt['pitch_midi'] and t['pitch_interval']==nxt['pitch_midi']-e['pitch_midi'];assert Q(t['duration_quarters'])==Q(nxt['duration_quarters']);assert Q(t['onset_delta_quarters'])==Q(nxt['onset_quarters'])-Q(e['onset_quarters']);assert Q(t['silence_quarters'])==Q(t['onset_delta_quarters'])-Q(e['duration_quarters'])>=0;total+=1
  ps=[e['pitch_midi'] for e in selected]
  for i in range(3,len(ps)-1):
   q=ps[i-3:i+1];n=ps[i+1];d=[b-a for a,b in zip(q,q[1:])];kind=None
   if all(x>0 for x in d):kind='direction_continue' if n>q[-1] else 'direction_exit'
   elif all(x<0 for x in d):kind='direction_continue' if n<q[-1] else 'direction_exit'
   elif len(set(q))==1:kind='repeat_continue' if n==q[-1] else 'repeat_exit';repeat_studies.add(l['study_number'])
   if kind:counts[kind]+=1
  for i in (3,len(l['targets'])-1):
   notes,_=runtime_window_notes(l['notes'],i,16,l['meter']);payload=dict(project=dict(version=1,tempo=80,numerator=l['meter'][0],denominator=l['meter'][1],tracks=[dict(id='lead',role='melody',instrument='piano',notes=notes)]),selected_track_id='lead');assert prepare_history(payload)[3]==midi_note_history(notes,l['meter']);parity+=1
 assert total==r['targets']==11304 and counts==r['coverage'];assert counts['repeat_exit'] and counts['repeat_continue'];assert len({l['group'] for l in lines})==1
 out=dict(complete=True,report_sha256=sha(rp),candidate_sha256=r['candidate_sha256'],original_source_headers_and_events_verified=True,targets_verified=total,coverage=counts,repeat_support_studies=sorted(repeat_studies),runtime_parity_checks=parity,research_training_admitted=True,production_admitted=False,source_license='CC-BY-SA-3.0',scope='Historically TRAIN-exposed collection, exact ordinary span contract verified; personal research only, not musicality or commercial-weight approval. Repetition support concentrated in two studies; retain genuine repeats. No new blind source or root-cause claim.',models_loaded=False,optimizer_updates=0,installed=False,promoted=False);(ROOT/'training/reports/studio-horn-spans-v251-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
