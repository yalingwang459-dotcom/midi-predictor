#!/usr/bin/env python3
"""Archive pinned independent variation families, preserving polyphony and license."""
import argparse, hashlib, json, re, subprocess
from pathlib import Path
import lilypond
ROOT = Path(__file__).resolve().parents[1]
REV = '2144afd6f52d56c5b6995b8b589ef1268b3139f0'
SOURCES = [
 ('beethoven-op76','BeethovenLv:Op76','Public Domain','ftp/BeethovenLv/O76/Six_Variations_Opus76','Six_Variations_Opus76.ly',6),
 ('beethoven-woo78','BeethovenLv:WoO78','Public Domain','ftp/BeethovenLv/WoO78/seven_variations_opuswoo78','seven_variations_opuswoo78.ly',7),
 ('giuliani-op38','GiulianiM:Op38','Creative Commons Attribution-ShareAlike 3.0','ftp/GiulianiM/O38/SixVariations/SixVariations-lys','SixVariations.ly',6),
]
def digest(b): return hashlib.sha256(b).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--source-repo',type=Path,default=Path('/tmp/solo-score-mutopia'));p.add_argument('--out',type=Path,default=ROOT/'training/runs/variation-sources-v81');a=p.parse_args()
 a.out.mkdir(parents=True,exist_ok=False);reports=[]
 for slug,work,license,directory,entry,n in SOURCES:
  archive=ROOT/'training/source-candidates'/slug;archive.mkdir(exist_ok=True)
  run=a.out/slug;run.mkdir();pending=[entry];seen=set();files=[]
  while pending:
   name=pending.pop(0)
   if name in seen:continue
   if Path(name).name!=name:raise ValueError('Unexpected source traversal')
   seen.add(name);path=f'{directory}/{name}'
   raw=subprocess.check_output(['git','-C',str(a.source_repo),'show',f'{REV}:{path}'])
   (archive/name).write_bytes(raw)
   version_args=[] if re.search(rb'\\version\s+"',raw) else ['--from='+re.search(r'\\version\s+"([^"]+)"',(archive/entry).read_text()).group(1)]
   converted=subprocess.run([str(lilypond.executable('convert-ly')),*version_args,str((archive/name).resolve())],capture_output=True,check=True)
   (run/name).write_bytes(converted.stdout);(run/(name+'.convert.log')).write_bytes(converted.stderr)
   pending.extend(re.findall(r'\\include\s+"([^"]+)"',raw.decode()))
   files.append(dict(path=name,repository_path=path,sha256=digest(raw),converted_sha256=digest(converted.stdout)))
  source=(archive/entry).read_text();assert f'copyright = "{license}"' in source
  with (run/'compile.log').open('w') as log:
   result=subprocess.run([str(lilypond.executable()),'-dno-print-pages','-o',str((run/'score').resolve()),str((run/entry).resolve())],stdout=log,stderr=subprocess.STDOUT)
  midi=sorted(run.glob('*.midi'))
  import mido
  summaries=[]
  for file in midi:
   m=mido.MidiFile(file);onsets=[]
   for track in m.tracks:
    tick=0
    for event in track:
     tick+=event.time
     if event.type=='note_on' and event.velocity>0:onsets.append((tick,event.note,event.channel))
   counts={}
   for tick,_,_ in onsets:counts[tick]=counts.get(tick,0)+1
   summaries.append(dict(file=file.name,sha256=digest(file.read_bytes()),tracks=len(m.tracks),ticks_per_quarter=m.ticks_per_beat,note_attacks=len(onsets),simultaneous_attack_times=sum(v>1 for v in counts.values())))
  report=dict(canonical_work=work,composer=work.split(':')[0],declared_variations=n,independent_works=1,edition_license=license,source_revision=REV,source_repository='https://github.com/MutopiaProject/MutopiaProject',entry=entry,files=files,compile_returncode=result.returncode,midi=summaries,training_admitted=False,optimizer_updates=0,status='COMPILED_POLYPHONIC_SOURCE_MELODY_AND_FORM_AUDIT_PENDING' if result.returncode==0 and midi else 'SOURCE_COMPILE_FAILED',limitations=['Preserve simultaneous notes and independent voices; do not flatten into a monophonic sequence or assume highest note is melody.','Variation names are source family metadata, not verified note/phrase alignment.','All variations, editions and transpositions must share one canonical-work split.','Edition license retained separately; no commercial model clearance asserted.'])
  (archive/'candidate.json').write_text(json.dumps(report,indent=2)+'\n');reports.append(report)
 report=dict(status='INDEPENDENT_SOURCE_FAMILIES_ARCHIVED_NOT_ADMITTED',new_independent_works=len(reports),new_composers=sorted(set(r['composer'] for r in reports)),source_families=reports,optimizer_updates=0,studio_modified=False)
 (ROOT/'training/reports/variation-sources-v81-audit.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps({r['canonical_work']:[r['status'],len(r['files']),len(r['midi'])] for r in reports},indent=2))
 if any(r['compile_returncode']!=0 or not r['midi'] for r in reports):raise SystemExit(1)
if __name__=='__main__':main()
