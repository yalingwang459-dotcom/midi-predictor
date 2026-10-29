#!/usr/bin/env python3
"""Descriptive melodic-stagnation audit; never changes output probabilities."""
import json, statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def longest(values,predicate):
 best=run=0
 for v in values:
  run=run+1 if predicate(v) else 0;best=max(best,run)
 return best

def metrics(notes):
 pitches=[n[2] for n in notes];ds=[b-a for a,b in zip(pitches,pitches[1:])];dur=[n[3] for n in notes]
 return dict(second_fraction=sum(1<=abs(d)<=2 for d in ds)/max(1,len(ds)),same_or_second_run=longest(ds,lambda d:abs(d)<=2),second_run=longest(ds,lambda d:1<=abs(d)<=2),pitch_range=max(pitches)-min(pitches),unique_pitches=len(set(pitches)),unique_durations=len(set(dur)),identical_duration_run=longest([a==b for a,b in zip(dur,dur[1:])],bool)+1,repeated_interval_trigrams=len(ds)-2-len(set(tuple(ds[i:i+3]) for i in range(max(0,len(ds)-2)))))
def aggregate(rows):
 return {k:dict(median=statistics.median(r[k] for r in rows),mean=statistics.mean(r[k] for r in rows),maximum=max(r[k] for r in rows)) for k in rows[0] if isinstance(rows[0][k],(int,float))}
def main():
 report=json.loads((ROOT/'training/reports/motif-posterior-v57-regression.json').read_text());generated=[dict(id=c['id'],duration_seed=run['duration_seed'],**metrics(c['result']['events'])) for run in report['runs'] for c in run['cases']]
 # Composition-balanced source snapshots, selected without looking at metrics.
 source={}
 with (ROOT/'training/data/native-history-personal-v51/validation.jsonl').open() as f:
  for line in f:
   r=json.loads(line);ns=r['note_context']+[r['note_target']]
   if len(ns)>=24 and r['composition_id'] not in source:source[r['composition_id']]=dict(style=r['style'],**metrics(ns[-24:]))
 previews=json.loads((ROOT/'training/runs/motif-preview-v57/raw-output.json').read_text());preview=[dict(title=r['title'],label=r['label'],**metrics(r['result']['events'])) for r in previews]
 out=dict(status='REJECTED_BY_USER_FOR_MUSICALITY',not_a_fix_or_training_run=True,generated_trajectories=len(generated),source_compositions=len(source),generated_summary=aggregate(generated),source_summary=aggregate(list(source.values())),preview=preview,interpretation='Descriptive only: seconds and repeated rhythms are legal musical material. Frequency alone is not quality. Source snapshots and cold-start generated contexts are not paired and cannot establish model superiority.',acceptance='Passing same24/alternating24 is insufficient. Require phrase-level listener approval; include second-motion persistence, transposed motif recurrence and rhythmic stagnation in future comparisons. Do not impose a blanket ban on seconds.',generated=generated)
 p=ROOT/'training/reports/melodic-stagnation-v58-audit.json';p.write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n');print(json.dumps({k:out[k] for k in ('generated_trajectories','source_compositions','generated_summary','source_summary','preview')},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
