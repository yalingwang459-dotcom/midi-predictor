"""Restore source archives, independently verify eligibility and MIDI-derived targets."""
import gzip,hashlib,json,sys,tarfile
from pathlib import Path
from fractions import Fraction as Q
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.score_reference import read_monophonic_midi
from training.midi_observation import midi_note_history
from training.research_note_backend import prepare_history

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def tokens(l):return [(t['pitch_interval'],str(Q(t['duration_quarters'])),str(Q(t['onset_delta_quarters'])),str(Q(t['silence_quarters']))) for t in l['targets']]
def main():
 evidence=[];new=[];parity=0
 for name in ('studio-paganini-v224','studio-loeillet-v225'):
  folder=ROOT/'training/research-archives'/name;rp=ROOT/'training/reports'/f'{name}.json';r=json.loads(rp.read_text());pp=ROOT/'training/reports'/f'{name}-protocol.json';assert sha(pp)==r['protocol_sha256'];archive=folder/'source-and-compiler-evidence.tar.gz';cp=folder/'candidates.json.gz';assert sha(archive)==r['archive_sha256'] and sha(cp)==r['candidate_sha256'];rows=json.loads(gzip.decompress(cp.read_bytes()));verified=0;rejections=0
  with tarfile.open(archive) as f:
   for member in f.getmembers():
    if member.isfile() and member.name.startswith('training/'):
     assert hashlib.sha256(f.extractfile(member).read()).hexdigest()==sha(ROOT/member.name)
   if name.endswith('v224'):
    assert not rows
    for src in r['sources']:
     for file in src['files']:assert sha(ROOT/file['local_path'])==file['source_sha256']
     for result in src['results']:
      assert not result['eligible'];assert sha(ROOT/result['file'])==result['sha256']
      try:read_monophonic_midi(ROOT/result['file'])
      except ValueError as e:assert str(e)==result['reason'];rejections+=1
      else:raise AssertionError('Rejected output unexpectedly accepted')
   else:
    for file in r['files']:assert sha(ROOT/file['path'])==file['sha256'] and sha(ROOT/file['converted_path'])==file['converted_sha256']
    for line in rows:
     result=next(x for x in r['results'] if x.get('midi_sha256')==line['source_MIDI_sha256']);m=read_monophonic_midi(ROOT/result['midi']);tpb=m['ticks_per_quarter'];assert all(x['tick']==0 for x in m['meters']);assert len(m['notes'])==len(line['notes'])==len(line['targets'])+1;assert midi_note_history(line['notes'],line['meter'])==line['history']
     for i,(a,b,t) in enumerate(zip(m['notes'],m['notes'][1:],line['targets'])):
      assert t['source_current_index']==i and t['source_target_index']==i+1 and t['pitch']==b['pitch'] and t['pitch_interval']==b['pitch']-a['pitch'];assert Q(t['duration_quarters'])==Q(b['duration_tick'],tpb) and Q(t['onset_delta_quarters'])==Q(b['onset_tick']-a['onset_tick'],tpb) and Q(t['silence_quarters'])==Q(max(0,b['onset_tick']-a['onset_tick']-a['duration_tick']),tpb);verified+=1
     for n in (4,16,32):
      notes=line['notes'][:n];meter=line['meter'];payload=dict(project=dict(version=1,tempo=80,numerator=meter[0],denominator=meter[1],tracks=[dict(id='lead',role='melody',instrument='flute',notes=notes)]),selected_track_id='lead');assert prepare_history(payload)[3]==midi_note_history(notes,meter);parity+=1
    new+=rows
  evidence.append(dict(source=name,archive_sha256=sha(archive),eligible_lines=len(rows),targets_verified=verified,rejected_polyphonic_outputs_reproduced=rejections))
 old=[]
 for name in ('studio-midi-v196','studio-repertoire-v205'):
  old+=json.loads(gzip.decompress((ROOT/'training/research-archives'/name/'candidates.json.gz').read_bytes()))
 lookup={}
 for line in old:
  seq=tokens(line)
  for i in range(len(seq)-15):lookup.setdefault(tuple(seq[i:i+16]),[]).append((line['line'],i))
 matches=[];whole=[]
 for line in new:
  seq=tokens(line)
  for prior in old:
   if seq==tokens(prior):whole.append([line['line'],prior['line']])
  for i in range(len(seq)-15):
   if tuple(seq[i:i+16]) in lookup:matches.append(dict(new_line=line['line'],offset=i,prior=lookup[tuple(seq[i:i+16])]))
 assert not whole
 out=dict(complete=True,evidence=evidence,runtime_prepare_history_parity_checks=parity,new_candidate_lines=len(new),new_candidate_queries=sum(len(x['targets']) for x in new),new_work_groups=len({x['group'] for x in new}),whole_line_duplicates_vs_current_pools=whole,overlapping_16transition_rhythm_windows=matches,models_loaded=False,optimizer_updates=0,training_admitted=False,music_quality_verified=False,limitations='Named-source search and current-pool overlap audit do not exhaust older notation-based archives, alternate editions, or protected families. No fresh-blind claim. Loeillet is an accompanied trio flute part, not unaccompanied solo gold; all movements reserved together. 16transition matches are descriptive, not legal/plagiarism thresholds.')
 (ROOT/'training/reports/studio-new-sources-v224-v225-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='overlapping_16transition_rhythm_windows'},indent=2))
if __name__=='__main__':main()
