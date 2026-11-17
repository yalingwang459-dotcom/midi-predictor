#!/usr/bin/env python3
"""Candidate data in the exact Studio observation contract, not admitted/trained."""
import gzip,hashlib,json,sys,tarfile
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.score_reference import read_monophonic_midi
from training.midi_observation import midi_note_history,runtime_window_notes
from training.research_note_backend import prepare_history

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 auditpath=ROOT/'training/reports/studio-input-v195.json';audit=json.loads(auditpath.read_text());folder=ROOT/'training/research-archives/studio-midi-v196';folder.mkdir(exist_ok=True)
 frozen=json.loads((ROOT/'training/reports/cross-composer-v186-protocol.json').read_text());protected={s['group'] for s in json.loads((ROOT/'training/evaluation-reserved/fresh-melodies-v112/protocol.json').read_text())['sources']}|set(frozen['development_groups'])|{'BoismortierJBd:Op40:complete-collection'}
 meta={x['line']:x for x in json.loads(gzip.decompress((ROOT/'training/research-archives/cross-composer-v186/candidates.json.gz').read_bytes()))+json.loads(gzip.decompress((ROOT/'training/research-archives/expanded-sources-v193/candidates.json.gz').read_bytes()))}
 data=[];excluded=[];checks=0;witnesses=[]
 for item in audit['score_MIDI_feature_audit']:
  line=item['line']
  if 'excluded' in item:excluded.append(item);continue
  path=ROOT/item['midi_path'];assert sha(path)==item['midi_sha256'];r=read_monophonic_midi(path)
  if any(x['tick']>0 for x in r['meters']):excluded.append(dict(line=line,reason='Existing Studio importer rejects nonzero-tick time-signature events. Whole source preserved; no silent truncation or removal of meter events.'));continue
  if line in ('allemande','corrente','sarabande','bouree'):group='BachJS:BWV1013:all-editions';work='BachJS:BWV1013';split='train_candidate'
  else:group=meta[line]['group'];work=meta[line]['work'];split='development' if meta[line]['split']=='development' else 'train_candidate'
  if split=='train_candidate' and group in protected:raise ValueError('Protected group cannot enter TRAIN candidates')
  if split=='development' and group not in frozen['development_groups']:raise ValueError('Unexpected development group')
  meter=r['meters'][-1] if r['meters'] else dict(numerator=4,denominator=4);meter=[meter['numerator'],meter['denominator']];tpb=r['ticks_per_quarter'];notes=[];targets=[]
  for n in r['notes']:
   start=n['onset_tick']/tpb;end=(n['onset_tick']+n['duration_tick'])/tpb
   notes.append(dict(pitch=n['pitch'],start_beat=start,duration_beats=end-start,velocity=n['velocity']))
  history=midi_note_history(notes,meter)
  for i,(a,b) in enumerate(zip(r['notes'],r['notes'][1:])):
   targets.append(dict(source_current_index=i,source_target_index=i+1,pitch_interval=b['pitch']-a['pitch'],pitch=b['pitch'],role='note_attack',duration_quarters=str(Q(b['duration_tick'],tpb)),onset_delta_quarters=str(Q(b['onset_tick']-a['onset_tick'],tpb)),silence_quarters=str(Q(max(0,b['onset_tick']-a['onset_tick']-a['duration_tick']),tpb))))
  for i in sorted(set([0,min(2,len(targets)-1),min(3,len(targets)-1),len(targets)//2,len(targets)-1])):
   for length in (1,2,3,4,8,16,32):
    window,origin=runtime_window_notes(notes,i,length,meter)
    value=dict(project=dict(version=1,tempo=80,numerator=meter[0],denominator=meter[1],tracks=[dict(id='lead',role='melody',instrument='piano',notes=window)]),selected_track_id='lead')
    assert prepare_history(value)[3]==midi_note_history(window,meter);checks+=1
  data.append(dict(line=line,work=work,group=group,split=split,meter=meter,source_MIDI_sha256=sha(path),notes=notes,history=history,targets=targets,training_ready=False));witnesses.append(path)
 blob=gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0);(folder/'candidates.json.gz').write_bytes(blob)
 with tarfile.open(folder/'MIDI-witnesses.tar.gz','w:gz') as tar:
  for p in witnesses:tar.add(p,arcname=str(p.relative_to(ROOT/'training/runs')))
 report=dict(complete=True,optimizer_updates=0,training_ready=False,installed=False,promoted=False,source_audit_sha256=sha(auditpath),candidate_sha256=sha(folder/'candidates.json.gz'),train_candidate_lines=sum(d['split']=='train_candidate' for d in data),train_candidate_works=len({d['work'] for d in data if d['split']=='train_candidate'}),train_candidate_queries=sum(len(d['targets']) for d in data if d['split']=='train_candidate'),development_queries=sum(len(d['targets']) for d in data if d['split']=='development'),runtime_prepare_history_parity_checks=checks,excluded_sources=excluded,protected_groups=sorted(protected),history_lengths=[1,2,3,4,8,16,32],scope='Task-alignment candidate only. All target pitches/timings from verified original MIDI ticks; current written rectangles use native-style float end-minus-start and shared Studio encoder. Source-symbol phases/first-tie durations/grace tags are not inserted into MIDI observations. No quantization, note replacement, guessed pickups, invented successor labels, extra music, model changes or optimizer updates. Fixed-meter-compatible observed windows preserve contiguous source order and use only observed notes to rebase. Dev groups never admitted to TRAIN. Existing source-score dataset remains intact. Not a musicality cure.')
 (ROOT/'training/reports/studio-midi-task-v196.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
