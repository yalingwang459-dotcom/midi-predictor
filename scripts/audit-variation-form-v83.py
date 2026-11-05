#!/usr/bin/env python3
"""Measure written volta boundaries through LilyPond's clock, no rhythmic alignment."""
import argparse,json,sys,hashlib,subprocess,re
from pathlib import Path
from fractions import Fraction
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import lilypond,mido
from training.source_repeat_markers import instrument_repeats
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'training/runs/variation-form-v83');p.add_argument('--baseline',type=Path,default=ROOT/'training/runs/variation-sources-v81-retry/giuliani-op38');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
 src=ROOT/'training/source-candidates/giuliani-op38';meta=json.loads((src/'candidate.json').read_text());entry=meta['entry'];roles=['theme']+[f'variation{i}' for i in range(1,7)];parts=['thema.ly','vari.ly','varii.ly','variii.ly','variv.ly','varv.ly','varvi.ly'];labels={};version=re.search(r'\\version\s+"([^"]+)"',(src/entry).read_text()).group(1)
 for item in meta['files']:
  original=src/item['path'];assert sha(original)==item['sha256'];cmd=[str(lilypond.executable('convert-ly'))]
  if not re.search(r'\\version\s+"',original.read_text()):cmd+=['--from='+version]
  converted=subprocess.run(cmd+[str(original)],capture_output=True,check=True).stdout
  assert hashlib.sha256(converted).hexdigest()==item['converted_sha256']
  text=converted.decode()
  if item['path'] in parts:
   role=roles[parts.index(item['path'])];text,labels[role]=instrument_repeats(text)
   # Role is an explicit constant attached to this included source score.
   text=text.replace('(form-write ctx ', '(form-write ctx "'+role+'" ')
  (a.out/item['path']).write_text(text)
 scheme=r'''
#(define form-port (open-output-file OUTPUT_PATH))
#(define (form-write ctx role section edge)
  (let ((m (ly:context-current-moment ctx)))
   (format form-port "~a\t~a\t~a\t~a\t~a\t~a\n" role section edge (* 4 (ly:moment-main m)) (* 4 (ly:moment-grace m)) (ly:context-id ctx))
   (force-output form-port)))
'''.replace('OUTPUT_PATH',json.dumps(str((a.out/'form.tsv').resolve())))
 path=a.out/entry;text=path.read_text();m=re.search(r'\\version\s+"[^"]+"',text);path.write_text(text[:m.end()]+scheme+text[m.end():])
 with (a.out/'compile.log').open('w') as log:subprocess.run([str(lilypond.executable()),'-dno-print-pages','-o',str((a.out/'observed').resolve()),str(path.resolve())],stdout=log,stderr=subprocess.STDOUT,check=True)
 positions={}
 for line in (a.out/'form.tsv').read_text().splitlines():
  role,section,edge,main,grace,voice=line.split('\t');assert voice=='upperVoice';assert Fraction(grace)==0
  positions.setdefault((role,int(section),edge),set()).add(Fraction(main))
 assert all(len(v)==1 for v in positions.values())
 data=json.loads((src/'named-voices-quarantined.json').read_text());summaries=[]
 for role in roles:
  voice=next(v for v in data['voices'] if v['role']==role and v['source_voice']=='upperVoice');events=voice['events'];end=max(Fraction(e['onset_quarters'])+Fraction(e['duration_quarters']) for e in events if e['kind'] in ('note','rest') and not e['is_grace']);sections=[]
  for label in labels[role]:
   number=label['section'];start=next(iter(positions[role,number,'start']));stop=next(iter(positions[role,number,'end']));assert stop>start
   sections.append(dict(**label,start_quarters=str(start),end_quarters=str(stop),written_duration_quarters=str(stop-start)))
  assert len(sections)==2 and sections[0]['start_quarters']=='0' and sections[0]['end_quarters']==sections[1]['start_quarters']
  stop=Fraction(sections[-1]['end_quarters']);assert end>=stop
  summaries.append(dict(role=role,sections=sections,written_upper_voice_end_quarters=str(end),unrepeated_tail_quarters=str(end-stop),meaning='Written repeat-body boundaries, not formal phrase or note alignment.'))
 verified=[]
 for old in meta['midi']:
  baseline=a.baseline/old['file'];assert sha(baseline)==old['sha256'];observed=a.out/('observed'+old['file'].removeprefix('score'));b=mido.MidiFile(baseline);o=mido.MidiFile(observed)
  assert b.ticks_per_beat==o.ticks_per_beat and [[m.dict() for m in t] for t in b.tracks]==[[m.dict() for m in t] for t in o.tracks]
  verified.append(old['file'])
 report=dict(status='SOURCE_VOLTA_CLOCKS_VERIFIED_NOT_TRAINING_ADMITTED',canonical_work=meta['canonical_work'],sections=summaries,midi_message_identity=verified,training_admitted=False,optimizer_updates=0,limitations=['Written sections are not unfolded performance repeats.','Equal nominal positions do not prove melody or phrase correspondence.','Preserve pickup and differing lengths; no time stretching, pitch-rank selection or trimming.'])
 (ROOT/'training/reports/variation-form-v83-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
