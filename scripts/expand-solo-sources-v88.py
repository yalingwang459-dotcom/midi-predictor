#!/usr/bin/env python3
"""Archive independent unaccompanied sources and measure exact notation eligibility."""
import argparse,gzip,hashlib,json,re,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import lilypond,mido
from training.notation_events import engraver_source,parse_export
from training.monophonic_admission import check_line,next_event_rows
ROOT=Path(__file__).resolve().parents[1];REV='2144afd6f52d56c5b6995b8b589ef1268b3139f0'
SOURCES=[
 ('cpe-wq132','BachCPE:Wq132-H562','ftp/BachCPE/Wq132/Sonata_solo_flute_a_min-fl/Sonata_solo_flute_a_min-fl.ly'),
 ('bach-1001-presto','BachJS:BWV1001','ftp/BachJS/BWV1001/bwv-1001_4/bwv-1001_4.ly'),
 ('bach-1003-allegro','BachJS:BWV1003','ftp/BachJS/BWV1003/bwv-1003_4/bwv-1003_4.ly'),
 ('bach-1005-allegro','BachJS:BWV1005','ftp/BachJS/BWV1005/bwv-1005_4/bwv-1005_4.ly'),
 ('bach-1006-preludio','BachJS:BWV1006-family','ftp/BachJS/BWV1006/bwv-1006_1/bwv-1006_1.ly'),
 ('bach-1006-gigue','BachJS:BWV1006-family','ftp/BachJS/BWV1006/bwv-1006_7/bwv-1006_7.ly'),
 ('quantz-capricio','QuantzJJ:Capricio:Gieddes-I17-mu6310.0860','ftp/QuantzJJ/Capricio/Capricio.ly')]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,default=Path('/tmp/solo-score-mutopia'));p.add_argument('--out',type=Path,default=ROOT/'training/runs/solo-expansion-v88');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);reports=[];allrows=[]
 for slug,work,source_path in SOURCES:
  assert 'BWV1013' not in work
  folder=ROOT/'training/source-candidates'/slug;folder.mkdir(exist_ok=True);run=a.out/slug;run.mkdir();name=Path(source_path).name
  raw=subprocess.check_output(['git','-C',str(a.repo),'show',f'{REV}:{source_path}']);(folder/name).write_bytes(raw);source=raw.decode();license=re.search(r'copyright\s*=\s*"([^"]+)"',source).group(1)
  converted=subprocess.run([str(lilypond.executable('convert-ly')),str((folder/name).resolve())],capture_output=True);(run/'convert.log').write_bytes(converted.stderr)
  report=dict(canonical_work=work,source_repository='https://github.com/MutopiaProject/MutopiaProject',source_revision=REV,source_path=source_path,source_sha256=sha(folder/name),source_edition_license=license,training_admitted=False,optimizer_updates=0)
  if converted.returncode:report['status']='OFFICIAL_CONVERSION_FAILED';reports.append(report);continue
  text=converted.stdout.decode();report['converted_sha256']=hashlib.sha256(converted.stdout).hexdigest();(run/name).write_text(text)
  for variant in ['baseline','observed']:
   compiled=text
   if variant=='observed':
    m=re.search(r'\\version\s+"[^"]+"',text);compiled=text[:m.end()]+'\n'+engraver_source((run/'events.tsv').resolve())+text[m.end():]
   input_file=run/(variant+'.ly');input_file.write_text(compiled)
   with (run/(variant+'.log')).open('w') as log:result=subprocess.run([str(lilypond.executable()),'-dno-print-pages','-o',str((run/variant).resolve()),str(input_file.resolve())],stdout=log,stderr=subprocess.STDOUT)
   if result.returncode:break
  if result.returncode:report['status']='COMPILE_FAILED';reports.append(report);continue
  before=sorted(run.glob('baseline*.midi'));after=sorted(run.glob('observed*.midi'));assert before and len(before)==len(after)
  for b,o in zip(before,after):
   bm,om=mido.MidiFile(b),mido.MidiFile(o);assert bm.ticks_per_beat==om.ticks_per_beat and [[m.dict() for m in t] for t in bm.tracks]==[[m.dict() for m in t] for t in om.tracks]
  streams=parse_export((run/'events.tsv').read_text());checks=[]
  note_streams=sum(any(e['kind']=='note' for e in events) for events in streams.values())
  ambiguous_contexts=note_streams!=len(before)
  for stream,events in sorted(streams.items()):
   if not any(e['kind']=='note' for e in events):continue
   check=check_line(events);rows=[]
   if ambiguous_contexts:check['structurally_eligible']=False;check['reasons'].append('multiple_compiler_voices_per_score_unresolved')
   if check['structurally_eligible']:
    try:rows=next_event_rows(events,work,slug+':stream'+str(stream))
    except ValueError:check['structurally_eligible']=False;check['reasons'].append('rest_outside_runtime_0_to_48')
   allrows.extend(rows);checks.append(dict(stream=stream,structurally_eligible=check['structurally_eligible'],reasons=check['reasons'],principal_note_count=check['principal_note_count'],records=len(rows)))
  report.update(status='SOLO_SOURCE_COMPILED_ELIGIBILITY_MEASURED',midi_message_identity_verified=True,midi_outputs=len(before),streams=checks,records=sum(x['records'] for x in checks),split_group=work)
  (folder/'notation-events-quarantined.json').write_text(json.dumps(dict(canonical_work=work,source_edition_license=license,training_admitted=False,streams={str(s):ev for s,ev in streams.items()}),separators=(',',':'))+'\n')
  (folder/'candidate.json').write_text(json.dumps(report,indent=2)+'\n');reports.append(report);print(slug,[(c['principal_note_count'],c['records'],c['reasons']) for c in checks],flush=True)
 archive=ROOT/'training/research-archives/solo-expansion-v88';archive.mkdir(exist_ok=True);content=''.join(json.dumps(row,separators=(',',':'))+'\n' for row in allrows).encode()
 with (archive/'review-records.jsonl.gz').open('wb') as stream:
  with gzip.GzipFile(filename='',fileobj=stream,mode='wb',mtime=0) as z:z.write(content)
 assert gzip.decompress((archive/'review-records.jsonl.gz').read_bytes())==content
 report=dict(status='INDEPENDENT_SOLO_EXPANSION_REVIEW_ONLY',source_files=len(reports),candidate_work_groups=sorted(set(r['canonical_work'] for r in reports)),eligible_work_groups=sorted(set(r['canonical_work'] for r in allrows)),sources=reports,records=len(allrows),uncompressed_sha256=hashlib.sha256(content).hexdigest(),training_admitted=False,optimizer_updates=0,limitations=['BWV1006 movements and BWV1006a transcriptions share one work family; never split them across train and validation. BWV1013 remains reserved.','Source membership in unaccompanied repertoire is not independent aesthetic approval; mostly Baroque sources do not establish cross-style coverage.','Structural gate excludes entire ornate/tied/chordal/off-grid streams; rejected source events remain archived intact.','No velocity or harmonic labels, unfolding assumptions, inference pitch rules or automatic model promotion.','CC BY-SA editions retain their own version and attribution; not commercially cleared model data.'])
 (ROOT/'training/reports/solo-expansion-v88-audit.json').write_text(json.dumps(report,indent=2)+'\n');print('records',len(allrows),'eligible work groups',report['eligible_work_groups'])
if __name__=='__main__':main()
