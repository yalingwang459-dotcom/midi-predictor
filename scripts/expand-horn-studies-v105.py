#!/usr/bin/env python3
"""Archive all 60 Kopprasch Op6 studies; exact-source and instrument-pitch audit."""
import argparse,copy,gzip,hashlib,json,re,subprocess,sys,time
from pathlib import Path
from fractions import Fraction
import lilypond,mido
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.notation_events import engraver_source,parse_export
from training.grace_notation import next_attack_rows
from training.score_reference import read_monophonic_midi
from training.observed_meter import timing_trace
from training.source_repeat_markers import code_mask,closing_brace
REV='2144afd6f52d56c5b6995b8b589ef1268b3139f0'
SOURCE='ftp/KoppraschG/O6/KoppraschEtudesOp6/KoppraschEtudesOp6-lys'
GROUP='KoppraschG:Op6:complete-collection'
def sha(raw):return hashlib.sha256(raw).hexdigest()
def midi_equal(a,b,observer_tags=False):
 a,b=mido.MidiFile(a),mido.MidiFile(b)
 def messages(midi,strip):
  tracks=[]
  for track in midi.tracks:
   result=[]
   for msg in track:
    if strip and msg.type=='track_name' and re.fullmatch(r'audit-score-\d+:',msg.name):
     assert msg.time==0;continue
    result.append(msg.dict())
   tracks.append(result)
  return tracks
 return a.ticks_per_beat==b.ticks_per_beat and messages(a,False)==messages(b,observer_tags)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--repo',type=Path,default=Path('/tmp/solo-score-mutopia'));parser.add_argument('--resume-precompile',action='store_true');parser.add_argument('--resume-compiled',action='store_true');a=parser.parse_args();started=time.time();folder=ROOT/'training/source-candidates/kopprasch-op6';folder.mkdir(exist_ok=a.resume_precompile);original=folder/'original';original.mkdir(exist_ok=a.resume_precompile);converted=folder/'converted';converted.mkdir(exist_ok=a.resume_precompile);run=ROOT/'training/runs/horn-studies-v105';run.mkdir(exist_ok=a.resume_precompile)
 paths=subprocess.check_output(['git','-C',str(a.repo),'ls-tree','-r','--name-only',REV,SOURCE],text=True).splitlines();assert len(paths)==62;files=[]
 for path in paths:
  raw=subprocess.check_output(['git','-C',str(a.repo),'show',f'{REV}:{path}']);name=Path(path).name;(original/name).write_bytes(raw)
  if a.resume_precompile and (folder/'conversion-cache.json').exists():
   cache=json.loads((folder/'conversion-cache.json').read_text());prior=next(x for x in cache if x['source_path']==path);assert sha(raw)==prior['sha256'] and sha((converted/name).read_bytes())==prior['converted_sha256'];files.append(prior);continue
  result=subprocess.run([str(lilypond.executable('convert-ly')),'--from=2.11.34',str((original/name).resolve())],capture_output=True);(run/(name+'.convert.log')).write_bytes(result.stderr)
  if result.returncode:raise RuntimeError(f'Conversion failed: {name}')
  (converted/name).write_bytes(result.stdout);files.append(dict(source_path=path,sha256=sha(raw),converted_sha256=sha(result.stdout)))
 (folder/'conversion-cache.json').write_text(json.dumps(files,indent=2)+'\n')
 text=(original/'kopprasch.ly').read_text();assert re.search(r'copyright\s*=\s*"Creative Commons Attribution-ShareAlike 3.0"',text)
 roottext=(converted/'kopprasch.ly').read_text();version=re.search(r'\\version\s+"[^"]+"',roottext);compat="\n#(define (override-auto-beam-setting . ignored) (make-music 'SequentialMusic 'elements '()))\n#(define (revert-auto-beam-setting . ignored) (make-music 'SequentialMusic 'elements '()))\n";roottext=roottext[:version.end()]+compat+roottext[version.end():];mask=code_mask(roottext);blocks=[]
 for match in re.finditer(r'\\score\s*\{',mask):
  opening=match.end()-1;closing=closing_brace(mask,opening);blocks.append(roottext[match.start():closing+1])
 main_indices=[]
 for n in range(1,61):
  variables=[v for v in re.findall(r'(?m)^(kopp[A-Za-z]+)\s*=',(converted/f'kopp{n:02}.lyi').read_text()) if not v.endswith('Articulations')];assert len(variables)==1;variable=variables[0]
  matches=[i for i,b in enumerate(blocks) if re.search(r'\\'+re.escape(variable)+r'\b',code_mask(b))]
  assert len(matches)==1 and re.search(r'\\midi\b',code_mask(blocks[matches[0]]));main_indices.append(matches[0])
 assert len(blocks)==67 and main_indices==sorted(set(main_indices))
 examples=[i for i in range(len(blocks)) if i not in main_indices and 'Articulations' in blocks[i]]
 dummy=[i for i in range(len(blocks)) if i not in main_indices and i not in examples]
 assert len(examples)==6 and dummy==[0] and re.search(r'\\new Staff\s*\{ r4 \}',blocks[0])
 for label in ['baseline','observed']:
  source=roottext
  if label=='observed':
   # Tag each observer-only Staff with its exact source-score ordinal.
   spans=list(re.finditer(r'\\score\s*\{',mask))
   for index,match in reversed(list(enumerate(spans))):
    begin=match.start();end=closing_brace(mask,match.end()-1)+1;block=source[begin:end]
    tagged,count=re.subn(r'\\new Staff\b',lambda _:r'\new Staff = "audit-score-'+str(index)+'"',block,count=1);assert count==1
    source=source[:begin]+tagged+source[end:]
   observer=engraver_source((run/'events.tsv').resolve(),include_silence=True)
   observer=observer.replace('~a\\n"','~a\\t~a\\n"').replace('(car tf) (cdr tf) extra)',"(car tf) (cdr tf) extra (ly:context-id (ly:context-parent ctx)))")
   match=re.search(r'\\version\s+"[^"]+"',source);source=source[:match.end()]+'\n'+observer+source[match.end():]
  path=run/(label+'.ly')
  if a.resume_compiled:
   assert path.read_text()==source and 'compilation successfully completed' in (run/(label+'.log')).read_text();print('REUSED_COMPILED',label,flush=True);continue
  path.write_text(source)
  with (run/(label+'.log')).open('w') as log:
   result=subprocess.run([str(lilypond.executable()),'-I',str(converted.resolve()),'-dno-print-pages','-o',str((run/label).resolve()),str(path.resolve())],stdout=log,stderr=subprocess.STDOUT)
  if result.returncode:raise RuntimeError(f'Compile failed: {label}; see {run/(label+".log")}')
  print('COMPILED',label,flush=True)
 # LilyPond names files baseline.midi, baseline-1.midi, ..., baseline-59.midi.
 def midi_files(label):
  def order(path):
   suffix=path.stem[len(label):];return int(suffix[1:]) if suffix else 0
  return sorted(run.glob(label+'*.midi'),key=order)
 outputs={label:midi_files(label) for label in ['baseline','observed']}
 def output(label,n):return outputs[label][n]
 assert len(list(run.glob('baseline*.midi')))==len(list(run.glob('observed*.midi')))==61
 for n in range(61):
  assert midi_equal(output('baseline',n),output('observed',n),observer_tags=True)
  previous=run/'unshimmed-compiler-output'/output('baseline',n).name
  if previous.exists():assert midi_equal(previous,output('baseline',n))
 exported=(run/'events.tsv').read_text().splitlines();tags={};standard=[]
 for line in exported:
  fields=line.split('\t');assert len(fields)==13;stream=int(fields[0]);tag=fields[-1];assert tag.startswith('audit-score-')
  assert stream not in tags or tags[stream]==tag;tags[stream]=tag;standard.append('\t'.join(fields[:12]))
 streams=parse_export('\n'.join(standard));selected=[]
 for index in main_indices:
  matched=[(stream,events) for stream,events in streams.items() if tags[stream]=='audit-score-'+str(index) and any(e['kind']=='note' for e in events)]
  assert matched;selected.append(matched)
 allrows=[];reports=[];archive_events={}
 for n,matched in enumerate(selected):
  if len(matched)!=1:
   number=n+1;work=f'KoppraschG:Op6:{number:02}';report=dict(canonical_work=work,collection_group=GROUP,study_number=number,observer_streams=[i for i,_ in matched],eligible=False,records=0,reason='Multiple compiler voices in full study; no voice selection or flattening',musical_midi_message_identity_verified=True,observer_adds_only_zero_time_audit_track_names=True)
   reports.append(report);archive_events[str(number)]=dict(canonical_work=work,written_streams={str(i):e for i,e in matched},eligible=False);print(number,False,0,report['reason'],flush=True);continue
  stream,events=matched[0]
  number=n+1;work=f'KoppraschG:Op6:{number:02}';written=[e['pitch_midi'] for e in events if e['kind']=='note'];midi_error=None
  try:sounding=[e['pitch'] for e in read_monophonic_midi(output('baseline',n+1))['notes']]
  except ValueError as error:sounding=[];midi_error=str(error)
  # The score carries transposition F: MIDI sounds seven semitones below written notes.
  # Principal ties may merge MIDI attacks, so pitch matching is only required after codec admission.
  report=dict(canonical_work=work,collection_group=GROUP,study_number=number,observer_stream=stream,source_attacks=len(written),midi_notes=len(sounding),midi_sha256=sha(output('baseline',n+1).read_bytes()),musical_midi_message_identity_verified=True,observer_adds_only_zero_time_audit_track_names=True,eligible=False,records=0,reason=None)
  declared=re.findall(r'\\transposition\s+([^\s{}]+)',(original/f'kopp{number:02}.lyi').read_text())
  if declared!=['f']:
   report['reason']='No explicit horn-in-F transposition in source; sounding-pitch convention unresolved';reports.append(report);archive_events[str(number)]=dict(canonical_work=work,observer_stream=stream,written_events=events,eligible=False);print(number,False,0,report['reason'],flush=True);continue
  concert=copy.deepcopy(events)
  for event in concert:
   if event['kind']=='note':event['pitch_midi']-=7;event['pitch_semitone_value']=str(Fraction(event['pitch_semitone_value'])-7)
  try:
   if midi_error:raise ValueError('Compiler MIDI monophony gate: '+midi_error)
   rows,tokens,trace=next_attack_rows(concert,work,f'kopprasch-op6:study{number:02}',include_silence=True)
   if not (written and len(written)==len(sounding) and all(b==p-7 for p,b in zip(written,sounding))):raise ValueError('Instrument transposition or source stream/MIDI order mismatch')
   assert [t['pitch'] for t in tokens if t['role'] in ['note','grace']]==sounding
   timing,states,resets=timing_trace(tokens,trace)
   for row in rows:row['split_group']=GROUP;row['collection_group']=GROUP;row['source_context']='Complete monophonic solo horn study; concert MIDI pitch, exact written durations, no dynamics targets.'
   allrows.extend(rows);report.update(eligible=True,records=len(rows),written_to_concert_semitones=-7,all_concert_pitch_attacks_match_midi=True,phase_resets=resets)
  except ValueError as error:report['reason']=str(error)
  archive_events[str(number)]=dict(canonical_work=work,observer_stream=stream,written_events=events,concert_events=concert,eligible=report['eligible'])
  reports.append(report);print(number,report['eligible'],report['records'],report['reason'],flush=True)
 (folder/'notation-events-quarantined.json').write_text(json.dumps(dict(collection_group=GROUP,source_edition_license='CC-BY-SA-3.0',training_admitted=False,studies=archive_events),separators=(',',':'))+'\n')
 (folder/'candidate.json').write_text(json.dumps(dict(source_repository='https://github.com/MutopiaProject/MutopiaProject',source_revision=REV,source_edition_license='CC-BY-SA-3.0',maintainer='Jay Anderson',source_files=files,collection_group=GROUP,studies=reports,training_admitted=False),indent=2)+'\n')
 archive=ROOT/'training/research-archives/horn-studies-v105';archive.mkdir(exist_ok=False);raw=''.join(json.dumps(r,separators=(',',':'))+'\n' for r in allrows).encode();target=archive/'review-records.jsonl.gz';target.write_bytes(gzip.compress(raw,mtime=0));assert gzip.decompress(target.read_bytes())==raw
 out=dict(status='SOURCE_EXPANSION_EXACT_NOTATION_REVIEW_ONLY',source_revision=REV,source_files=files,collection_group=GROUP,source_edition_license='CC-BY-SA-3.0',studies=reports,source_studies=60,auxiliary_example_scores=6,dummy_numbering_scores=1,main_score_indices=main_indices,excluded_auxiliary_score_indices=examples,eligible_studies=sum(r['eligible'] for r in reports),records=len(allrows),uncompressed_sha256=sha(raw),notation_archive_sha256=sha((folder/'notation-events-quarantined.json').read_bytes()),all_61_midi_pairs_identical_except_added_zero_time_audit_track_names=True,compatibility_scope='Two removed auto-beam-setting layout procedures return empty zero-duration music; every original compiler-produced MIDI message checked unchanged.',compatibility_sha256=sha(compat.encode()),seconds=time.time()-started,optimizer_updates=0,training_admitted=False,music_quality_verified=False,installed=False,limitations=['All 60 studies belong to one composer and collection; do not treat them as 60 independent style domains or split collection variants across training and validation.','Complete studies with unsupported ties/chords/clock ambiguity remain excluded, not cropped or relabeled.','Written originals retained; admitted concert pitches match the compiler MIDI note-for-note using the explicit horn-in-F transposition.','No inferred phrase, harmony, velocity or musical-quality labels; solo educational repertoire is not evidence that a model already learned phrase structure.','CC BY-SA3 edition attribution retained; personal research scope only, no commercial clearance or Studio update.'])
 (ROOT/'training/reports/horn-studies-v105-audit.json').write_text(json.dumps(out,indent=2)+'\n');print('COMPLETE',out['eligible_studies'],out['records'],flush=True)
if __name__=='__main__':main()
