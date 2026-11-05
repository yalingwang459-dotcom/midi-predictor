#!/usr/bin/env python3
"""Apply the fixed v85 local relation checker to both archived Beethoven works."""
import argparse,hashlib,json,re,subprocess,sys
from pathlib import Path
from collections import Counter
from fractions import Fraction
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import lilypond,mido
from training.notation_events import engraver_source,parse_export
from training.octave_expansion import expansion_witness
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'training/runs/independent-octaves-v86');p.add_argument('--baseline',type=Path,default=ROOT/'training/runs/variation-sources-v81-retry');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);works=[]
 for slug in ['beethoven-op76','beethoven-woo78']:
  src=ROOT/'training/source-candidates'/slug;meta=json.loads((src/'candidate.json').read_text());assert len(meta['files'])==1;entry=meta['entry'];original=src/entry;assert sha(original)==meta['files'][0]['sha256'];run=a.out/slug;run.mkdir()
  raw=subprocess.run([str(lilypond.executable('convert-ly')),str(original)],capture_output=True,check=True).stdout;assert hashlib.sha256(raw).hexdigest()==meta['files'][0]['converted_sha256'];text=raw.decode()
  observer=engraver_source((run/'events.tsv').resolve())
  observer=observer.replace('#(define audit-next 0)','#(define audit-next 0)\n#(define staff-map (open-output-file '+json.dumps(str((run/'staff.tsv').resolve()))+'))')
  observer=observer.replace('(set! audit-next (+ audit-next 1))','(set! audit-next (+ audit-next 1))\n       (format staff-map "~a\\t~a\\t~a\\n" stream (ly:context-id ctx) (ly:context-id (ly:context-parent ctx)))\n       (force-output staff-map)')
  m=re.search(r'\\version\s+"[^"]+"',text);text=text[:m.end()]+'\n'+observer+text[m.end():];(run/entry).write_text(text)
  with (run/'compile.log').open('w') as log:subprocess.run([str(lilypond.executable()),'-dno-print-pages','-o',str((run/'observed').resolve()),str((run/entry).resolve())],stdout=log,stderr=subprocess.STDOUT,check=True)
  streams=parse_export((run/'events.tsv').read_text());identity={int(line.split('\t')[0]):line.split('\t')[1:] for line in (run/'staff.tsv').read_text().splitlines()};assert all(staff in ['up','down'] for voice,staff in identity.values())
  baseline=a.baseline/slug/'score.midi';assert sha(baseline)==meta['midi'][0]['sha256'];before=mido.MidiFile(baseline);after=mido.MidiFile(run/'observed.midi');assert before.ticks_per_beat==after.ticks_per_beat and [[m.dict() for m in t] for t in before.tracks]==[[m.dict() for m in t] for t in after.tracks]
  inventory=[]
  for stream,events in sorted(streams.items()):
   notes=[e for e in events if e['kind']=='note' and not e['is_grace']];counts=Counter(e['onset_quarters'] for e in notes)
   inventory.append(dict(stream=stream,source_voice_id=identity[stream][0],source_staff_id=identity[stream][1],principal_attacks=len(notes),chord_onset_count=sum(v>1 for v in counts.values())))
  comparisons=[]
  # Direction and checker fixed before seeing results: every lower-staff stream
  # against every upper-staff stream; report all, never choose a best score.
  for ref in inventory:
   if ref['source_staff_id']!='down':continue
   events=streams[ref['stream']];notes=[e for e in events if e['kind']=='note' and not e['is_grace']];counts=Counter(e['onset_quarters'] for e in notes);barriers={e['onset_quarters'] for e in events if e['kind']=='tie' or e['kind']=='note' and e['is_grace']};eligible=[e for e in notes if counts[e['onset_quarters']]==1 and e['onset_quarters'] not in barriers]
   for obs in inventory:
    if obs['source_staff_id']!='up':continue
    witnesses=[w for note in eligible if (w:=expansion_witness(note,streams[obs['stream']])) is not None]
    subdivisions=[w for w in witnesses if len(w['observed'])>1]
    comparisons.append(dict(reference_stream=ref['stream'],observed_stream=obs['stream'],eligible_reference_attacks=len(eligible),verified_local_matches=len(witnesses),subdivided_matches=len(subdivisions),nonmatches=len(eligible)-len(witnesses),relation_type_counts=dict(Counter(str((tuple(w['octave_offsets']),tuple(w['duration_fractions']))) for w in witnesses)),witnesses=witnesses))
  artifact=dict(canonical_work=meta['canonical_work'],edition_license=meta['edition_license'],source_sha256=sha(original),streams=[dict(**item,events=streams[item['stream']]) for item in inventory],training_admitted=False)
  (src/'staff-events-quarantined.json').write_text(json.dumps(artifact,indent=2)+'\n')
  works.append(dict(canonical_work=meta['canonical_work'],source_edition_license=meta['edition_license'],streams=inventory,all_cross_staff_comparisons=comparisons,midi_messages_unchanged=True,training_admitted=False))
 report=dict(status='FIXED_RELATION_CHECK_ON_TWO_INDEPENDENT_WORKS_NOT_MODEL_VALIDATION',checker_sha256=sha(ROOT/'training/octave_expansion.py'),works=works,optimizer_updates=0,limitations=['Named staff up/down does not imply melodic function. Anonymous/numbered voice streams are compiler contexts, not whole-work melodic identities.','Checker and down-to-up direction were fixed; all stream pairs and nonmatches retained. Pair denominators overlap, so counts must not be pooled as independent examples.','Local common-pitch or octave coincidences do not establish a whole-work transformation or music quality.','No variation boundaries or theme correspondence are inferred here. No source flattening, model learning or decoder change.'])
 (ROOT/'training/reports/independent-octaves-v86-audit.json').write_text(json.dumps(report,indent=2)+'\n')
 for work in works:print(work['canonical_work'],len(work['streams']),'streams',len(work['all_cross_staff_comparisons']),'pairs',sum(x['subdivided_matches'] for x in work['all_cross_staff_comparisons']),'subdivided matches')
if __name__=='__main__':main()
