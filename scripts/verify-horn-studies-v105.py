#!/usr/bin/env python3
"""Independent complete-source, MIDI, exact-row and official conversion checks."""
import gzip,hashlib,json,re,subprocess,sys
from pathlib import Path
import lilypond,mido
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.grace_notation import next_attack_rows
from training.score_reference import read_monophonic_midi

def sha(raw):return hashlib.sha256(raw).hexdigest()
def messages(path,strip=False):
 m=mido.MidiFile(path);out=[]
 for track in m.tracks:
  result=[]
  for event in track:
   if strip and event.type=='track_name' and re.fullmatch(r'audit-score-\d+:',event.name):assert event.time==0;continue
   result.append(event.dict())
  out.append(result)
 return m.ticks_per_beat,out

def main():
 report=json.loads((ROOT/'training/reports/horn-studies-v105-audit.json').read_text());folder=ROOT/'training/source-candidates/kopprasch-op6';run=ROOT/'training/runs/horn-studies-v105';events=json.loads((folder/'notation-events-quarantined.json').read_text());raw=gzip.decompress((ROOT/'training/research-archives/horn-studies-v105/review-records.jsonl.gz').read_bytes());assert sha(raw)==report['uncompressed_sha256'];rows=[json.loads(line) for line in raw.splitlines()];assert len(rows)==11416 and len({(r['canonical_work'],r['source_line'],r['source_target_event_index']) for r in rows})==len(rows)
 for item in report['source_files']:
  name=Path(item['source_path']).name;original=folder/'original'/name;assert sha(original.read_bytes())==item['sha256'];assert sha((folder/'converted'/name).read_bytes())==item['converted_sha256'];converted=subprocess.run([str(lilypond.executable('convert-ly')),'--from=2.11.34',str(original.resolve())],capture_output=True,check=True);assert sha(converted.stdout)==item['converted_sha256']
 for n in range(61):
  suffix='' if n==0 else '-'+str(n);name='baseline'+suffix+'.midi';baseline=run/name;observed=run/('observed'+suffix+'.midi');assert messages(baseline)==messages(observed,True);unshimmed=run/'unshimmed-compiler-output'/name;assert messages(unshimmed)==messages(baseline)
 expected=[]
 for study in report['studies']:
  if not study['eligible']:continue
  n=study['study_number'];item=events['studies'][str(n)];written,concert=item['written_events'],item['concert_events'];assert len(written)==len(concert)
  assert re.findall(r'\\transposition\s+([^\s{}]+)',(folder/'original'/f'kopp{n:02}.lyi').read_text())==['f']
  for a,b in zip(written,concert):
   if a['kind']=='note':assert b['pitch_midi']==a['pitch_midi']-7 and b['pitch_semitone_value']==str(b['pitch_midi'])
   assert {k:v for k,v in a.items() if k not in ['pitch_midi','pitch_semitone_value']}=={k:v for k,v in b.items() if k not in ['pitch_midi','pitch_semitone_value']}
  regenerated,tokens,_=next_attack_rows(concert,study['canonical_work'],f'kopprasch-op6:study{n:02}',include_silence=True);midi=read_monophonic_midi(run/f'baseline-{n}.midi');assert [t['pitch'] for t in tokens if t['role'] in ['note','grace']]==[t['pitch'] for t in midi['notes']]
  for row in regenerated:
   row.update(split_group=report['collection_group'],collection_group=report['collection_group'],source_context='Complete monophonic solo horn study; concert MIDI pitch, exact written durations, no dynamics targets.')
  expected.extend(regenerated)
 assert expected==rows and len({r['canonical_work'] for r in rows})==34 and {r['split_group'] for r in rows}=={report['collection_group']}
 out=dict(all_checks_passed=True,official_conversions_repeated=62,midi_pairs_checked=61,precompatibility_midi_pairs_checked=61,whole_studies_reconstructed=34,exact_rows_reconstructed=len(rows),unique_collection_groups=1,training_performed=False,installed=False);(ROOT/'training/reports/horn-studies-v105-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
if __name__=='__main__':main()
