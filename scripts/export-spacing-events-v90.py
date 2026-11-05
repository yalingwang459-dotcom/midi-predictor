#!/usr/bin/env python3
"""Export actual source skips/multirests and rebuild affected review lines."""
import argparse,gzip,hashlib,json,re,subprocess,sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import lilypond,mido
from training.notation_events import engraver_source,parse_export
from training.grace_notation import next_attack_rows
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'training/runs/spacing-events-v90');p.add_argument('--baseline',type=Path,default=ROOT/'training/runs/solo-expansion-v88-verified');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);works=[];replacement=[];replaced_lines=set()
 for slug in ['cpe-wq132','bach-1006-gigue']:
  folder=ROOT/'training/source-candidates'/slug;meta=json.loads((folder/'candidate.json').read_text());name=Path(meta['source_path']).name;source=folder/name;assert sha(source)==meta['source_sha256'];run=a.out/slug;run.mkdir()
  converted=subprocess.run([str(lilypond.executable('convert-ly')),str(source)],capture_output=True,check=True).stdout;assert hashlib.sha256(converted).hexdigest()==meta['converted_sha256'];text=converted.decode();m=re.search(r'\\version\s+"[^"]+"',text);text=text[:m.end()]+'\n'+engraver_source((run/'events.tsv').resolve(),include_silence=True)+text[m.end():];(run/name).write_text(text)
  with (run/'compile.log').open('w') as log:subprocess.run([str(lilypond.executable()),'-dno-print-pages','-o',str((run/'extended').resolve()),str((run/name).resolve())],stdout=log,stderr=subprocess.STDOUT,check=True)
  baseline=sorted((a.baseline/slug).glob('baseline*.midi'));extended=sorted(run.glob('extended*.midi'));assert baseline and len(baseline)==len(extended)
  for b,e in zip(baseline,extended):
   before,after=mido.MidiFile(b),mido.MidiFile(e);assert before.ticks_per_beat==after.ticks_per_beat and [[m.dict() for m in t] for t in before.tracks]==[[m.dict() for m in t] for t in after.tracks]
  events=parse_export((run/'events.tsv').read_text());old_path=folder/'notation-events-quarantined.json';old=json.loads(old_path.read_text());checks=[]
  assert set(map(int,old['streams']))==set(events)
  for stream,ev in events.items():
   assert [e for e in ev if e['kind'] not in ('skip','multirest')]==old['streams'][str(stream)]
   line=slug+':stream'+str(stream);replaced_lines.add((meta['canonical_work'],line))
   try:rows,tokens,trace=next_attack_rows(ev,meta['canonical_work'],line,include_silence=True)
   except ValueError as error:
    checks.append(dict(stream=stream,records=0,codec_eligible=False,reason=str(error),explicit_spacing_events=[e for e in ev if e['kind'] in ('skip','multirest')]))
    continue
   assert len(trace)==len([e for e in ev if e['kind'] in ('note','rest','skip','multirest')]);replacement.extend(rows)
   added=[e for e in ev if e['kind'] in ('skip','multirest')]
   checks.append(dict(stream=stream,codec_eligible=True,records=len(rows),source_attacks=sum(t['role'] in ('note','grace') for t in tokens),explicit_spacing_events=added))
  artifact=dict(canonical_work=meta['canonical_work'],source_edition_license=meta['source_edition_license'],training_admitted=False,streams={str(k):v for k,v in events.items()});(folder/'spacing-events-quarantined.json').write_text(json.dumps(artifact,separators=(',',':'))+'\n')
  works.append(dict(canonical_work=meta['canonical_work'],original_event_archive_sha256=sha(old_path),old_events_unchanged=True,midi_outputs=len(baseline),midi_messages_unchanged=True,streams=checks))
 old_archive=ROOT/'training/research-archives/grace-events-v89/review-records.jsonl.gz';old_report=json.loads((ROOT/'training/reports/grace-events-v89-audit.json').read_text());old_raw=gzip.decompress(old_archive.read_bytes());assert hashlib.sha256(old_raw).hexdigest()==old_report['uncompressed_sha256']
 rows=[];removed=0
 for line in old_raw.splitlines():
  row=json.loads(line)
  if (row['canonical_work'],row['source_line']) in replaced_lines:removed+=1;continue
  row['target_intervening_timing']=row.pop('target_intervening_rests');rows.append(row)
 rows+=replacement;seen=set()
 for row in rows:
  key=(row['canonical_work'],row['source_line'],row['source_target_event_index']);assert key not in seen;seen.add(key)
  assert row['split_group']==row['canonical_work'] and not row['training_admitted']
  assert row['target']['role'] in ('note','grace') and all(t['role'] in ('rest','skip','multirest') for t in row['target_intervening_timing'])
 raw=''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows).encode();archive=ROOT/'training/research-archives/spacing-events-v90';archive.mkdir(exist_ok=True)
 with (archive/'review-records.jsonl.gz').open('wb') as f:
  with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as z:z.write(raw)
 assert gzip.decompress((archive/'review-records.jsonl.gz').read_bytes())==raw
 report=dict(status='SOURCE_SPACING_EXPORTED_WITHOUT_IMPUTATION_REVIEW_ONLY',works=works,old_records=len(old_raw.splitlines()),replaced_old_records=removed,new_replacement_records=len(replacement),records=len(rows),grace_targets=sum(r['target']['role']=='grace' for r in rows),work_groups=sorted(set(r['canonical_work'] for r in rows)),uncompressed_sha256=hashlib.sha256(raw).hexdigest(),training_admitted=False,optimizer_updates=0,limitations=['Skip is explicit source spacing, not silently relabeled as an audible rest.','Multi-measure rest preserves full written duration rather than repeating/trimming notes.','Spacing targets remain labels until observed; no future silence or grace offsets enter input.','Merged records replace affected v89 lines; counts must not be added to earlier review archives.','Six work groups are still a small mostly Baroque collection; no music-quality or commercial-model clearance asserted.','No optimizer updates, runtime codec replacement, installed Studio changes or installer.'])
 (ROOT/'training/reports/spacing-events-v90-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report[k] for k in ['records','replaced_old_records','new_replacement_records','grace_targets','work_groups']},indent=2))
if __name__=='__main__':main()
