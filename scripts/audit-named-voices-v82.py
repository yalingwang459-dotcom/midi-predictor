#!/usr/bin/env python3
"""Observe explicit source voices without extracting melody by pitch rank."""
import argparse, hashlib, json, re, subprocess, sys
from fractions import Fraction
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import lilypond
from training.notation_events import engraver_source, parse_export
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'training/runs/named-voices-v82');p.add_argument('--baseline',type=Path,default=ROOT/'training/runs/variation-sources-v81-retry/giuliani-op38');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
 src=ROOT/'training/source-candidates/giuliani-op38';meta=json.loads((src/'candidate.json').read_text());entry=meta['entry'];version=re.search(r'\\version\s+"([^"]+)"',(src/entry).read_text()).group(1)
 for f in meta['files']:
  original=src/f['path'];assert sha(original)==f['sha256']
  cmd=[str(lilypond.executable('convert-ly'))]
  if not re.search(r'\\version\s+"',original.read_text()):cmd+=['--from='+version]
  converted=subprocess.run(cmd+[str(original)],capture_output=True,check=True).stdout
  assert hashlib.sha256(converted).hexdigest()==f['converted_sha256']
  (a.out/f['path']).write_bytes(converted)
 observer=engraver_source((a.out/'events.tsv').resolve())
 observer=observer.replace('#(define audit-next 0)', '#(define audit-next 0)\n#(define voice-map (open-output-file '+json.dumps(str((a.out/'voices.tsv').resolve()))+'))')
 observer=observer.replace('(set! audit-next (+ audit-next 1))','(set! audit-next (+ audit-next 1))\n       (format voice-map "~a\\t~a\\n" stream (ly:context-id ctx))\n       (force-output voice-map)')
 path=a.out/entry;text=path.read_text();match=re.search(r'\\version\s+"[^"]+"',text);text=text[:match.end()]+'\n'+observer+text[match.end():];path.write_text(text)
 with (a.out/'compile.log').open('w') as log:subprocess.run([str(lilypond.executable()),'-dno-print-pages','-o',str((a.out/'observed').resolve()),str(path.resolve())],stdout=log,stderr=subprocess.STDOUT,check=True)
 streams=parse_export((a.out/'events.tsv').read_text());names={int(line.split('\t')[0]):line.split('\t')[1] for line in (a.out/'voices.tsv').read_text().splitlines()}
 roles=['theme']+['variation'+str(i) for i in range(1,7)];voices=[]
 role_map={};score_index=-1
 for stream,name in names.items():
  if name=='':score_index+=1
  else:role_map[stream]=roles[score_index]
 assert score_index==6
 assert not any(stream in streams and any(e['kind']=='note' for e in streams[stream]) for stream,name in names.items() if not name)
 for stream,events in sorted(streams.items()):
  if not names[stream]:continue
  notes=[e for e in events if e['kind']=='note'];main=[e for e in notes if not e['is_grace']];groups={}
  for e in main:groups.setdefault(e['onset_quarters'],[]).append(e)
  ordered=sorted(groups,key=Fraction);chords=sum(len(groups[t])>1 for t in ordered);overlaps=sum(max(Fraction(e['duration_quarters']) for e in groups[t])+Fraction(t)>Fraction(u) for t,u in zip(ordered,ordered[1:]))
  voices.append(dict(stream=stream,source_voice=names[stream],role=role_map[stream],notes=len(notes),principal_notes=len(main),grace_notes=len(notes)-len(main),chord_onsets=chords,overlapping_principal_onset_groups=overlaps,tie_events=sum(e['kind']=='tie' for e in events),events=events))
 assert len(voices)==19
 for role,file in zip(roles,['thema.ly','vari.ly','varii.ly','variii.ly','variv.ly','varv.ly','varvi.ly']):
  expected=list(dict.fromkeys(re.findall(r'\\context Voice = "([^"]+)"',(src/file).read_text())))
  assert [v['source_voice'] for v in voices if v['role']==role]==expected
 # Observer must leave every MIDI message unchanged (including delta times).
 import mido
 midi=[]
 for i,old in enumerate(meta['midi']):
  # v81 inventory is lexically sorted, so map by filename suffix explicitly.
  suffix=old['file'].removeprefix('score');file=a.out/('observed'+suffix)
  baseline=a.baseline/old['file']
  assert sha(baseline)==old['sha256']
  before=mido.MidiFile(baseline);after=mido.MidiFile(file)
  assert before.ticks_per_beat==after.ticks_per_beat
  assert [[m.dict() for m in t] for t in before.tracks]==[[m.dict() for m in t] for t in after.tracks]
  midi.append(dict(file=file.name,unchanged_messages=True))
 artifact=dict(canonical_work=meta['canonical_work'],edition_license=meta['edition_license'],training_admitted=False,voices=voices)
 (src/'named-voices-quarantined.json').write_text(json.dumps(artifact,indent=2)+'\n')
 report=dict(status='EXPLICIT_VOICES_VERIFIED_MELODY_FUNCTION_AND_FORM_PENDING',canonical_work=meta['canonical_work'],voices=[{k:v for k,v in item.items() if k!='events'} for item in voices],midi_message_identity=midi,training_admitted=False,optimizer_updates=0,limitations=['Named upperVoice is a notational identity, not proof of melodic function at every position.','Chords and ties are preserved; no pitch-ranking reduction or silence deletion.','No exact theme-to-variation note alignment, harmonic labels or model improvement established.'])
 (ROOT/'training/reports/named-voices-v82-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
