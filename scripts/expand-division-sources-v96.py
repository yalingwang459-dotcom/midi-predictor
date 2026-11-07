#!/usr/bin/env python3
"""Three named Playford melody/ground-bass editions, separate from fixed training."""
import argparse,gzip,hashlib,json,re,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import lilypond,mido
from training.notation_events import engraver_source,parse_export
from training.grace_notation import next_attack_rows
from training.score_reference import read_monophonic_midi
ROOT=Path(__file__).resolve().parents[1];REV='2144afd6f52d56c5b6995b8b589ef1268b3139f0'
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,default=Path('/tmp/solo-score-mutopia'));p.add_argument('--out',type=Path,default=ROOT/'training/runs/division-sources-v96');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);reports=[];allrows=[]
 for number in ['02','04','23']:
  slug='division-violin-'+number;name=slug+'.ly';sourcepath='ftp/Anonymous/'+slug+'/'+name;work='Anonymous:Playford1685:DivisionViolin:'+number;folder=ROOT/'training/source-candidates'/slug;folder.mkdir(exist_ok=True);run=a.out/slug;run.mkdir();raw=subprocess.check_output(['git','-C',str(a.repo),'show',f'{REV}:{sourcepath}']);(folder/name).write_bytes(raw);text=raw.decode();assert re.search(r'copyright\s*=\s*"Public Domain"',text);assert re.findall(r'\\(violin|groundbass)\s',text)==['violin','groundbass'];assert text.count('\\score')==2
  conversion=subprocess.run([str(lilypond.executable('convert-ly')),str((folder/name).resolve())],capture_output=True,check=True);converted=conversion.stdout;text=converted.decode();(run/'convert.log').write_bytes(conversion.stderr)
  for label in ['baseline','observed']:
   source=text
   if label=='observed':
    m=re.search(r'\\version\s+"[^"]+"',source);source=source[:m.end()]+'\n'+engraver_source((run/'events.tsv').resolve(),include_silence=True)+source[m.end():]
   (run/(label+'.ly')).write_text(source)
   with (run/(label+'.log')).open('w') as log:subprocess.run([str(lilypond.executable()),'-dno-print-pages','-o',str((run/label).resolve()),str((run/(label+'.ly')).resolve())],stdout=log,stderr=subprocess.STDOUT,check=True)
  before=sorted(run.glob('baseline*.midi'));after=sorted(run.glob('observed*.midi'));assert len(before)==len(after)==2
  for b,o in zip(before,after):
   bm,om=mido.MidiFile(b),mido.MidiFile(o);assert bm.ticks_per_beat==om.ticks_per_beat and [[m.dict() for m in t] for t in bm.tracks]==[[m.dict() for m in t] for t in om.tracks]
  streams=parse_export((run/'events.tsv').read_text());assert sorted(streams)==[0,1];notes=[e['pitch_midi'] for e in streams[0] if e['kind']=='note'];midi=read_monophonic_midi(run/'baseline.midi');assert [n['pitch'] for n in midi['notes']]==notes
  rows,tokens,trace=next_attack_rows(streams[0],work,slug+':violin',include_silence=True)
  for row in rows:row['collection_group']='Playford:DivisionViolin:1685';row['split_group']=row['collection_group'];row['source_context']='Violin melody over separately notated ground bass; not certified unaccompanied repertoire.'
  allrows.extend(rows);report=dict(canonical_work=work,collection_group='Playford:DivisionViolin:1685',title=re.search(r'(?:mutopiatitle|title)\s*=\s*"([^"]+)"',raw.decode()).group(1),source_repository='https://github.com/MutopiaProject/MutopiaProject',source_revision=REV,source_path=sourcepath,source_sha256=hashlib.sha256(raw).hexdigest(),converted_sha256=hashlib.sha256(converted).hexdigest(),source_edition_license='Public Domain',source_maintainer='Allen Garvin',source_role_order=['violin','groundbass'],midi_messages_unchanged=True,melody_midi_monophonic_verified=True,melody_source_attacks=len(notes),records=len(rows),ground_bass_training_records=0,training_admitted=False,used_in_v96_weighting_trial=False)
  (folder/'candidate.json').write_text(json.dumps(report,indent=2)+'\n');(folder/'notation-events-quarantined.json').write_text(json.dumps(dict(canonical_work=work,source_edition_license='Public Domain',source_roles={'0':'violin','1':'groundbass'},streams=streams,training_admitted=False),separators=(',',':'))+'\n');reports.append(report);print(number,len(notes),len(rows),flush=True)
 archive=ROOT/'training/research-archives/division-sources-v96';archive.mkdir(exist_ok=True);content=''.join(json.dumps(r,separators=(',',':'))+'\n' for r in allrows).encode()
 with (archive/'review-records.jsonl.gz').open('wb') as f:
  with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as z:z.write(content)
 assert gzip.decompress((archive/'review-records.jsonl.gz').read_bytes())==content
 report=dict(status='NAMED_MELODY_SOURCE_EXPANSION_REVIEW_ONLY_NOT_USED_IN_WEIGHTING_TRIAL',sources=reports,new_named_works=3,new_collection_groups=1,records=len(allrows),uncompressed_sha256=hashlib.sha256(content).hexdigest(),optimizer_updates=0,training_admitted=False,limitations=['Three distinct named tunes, but all share one edition/collection group; keep that group together in future data splits.','Violin is explicitly notated over separate ground bass; do not call it certified unaccompanied repertoire or turn bass into extra melody examples.','Each complete original edition and both note streams retained; no highest-pitch extraction or cropping.','These new source records are not mixed into the current work-weighting experiment.','Public Domain edition attribution retained; structural checks do not establish musicality or model improvement.'])
 (ROOT/'training/reports/division-sources-v96-audit.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
