#!/usr/bin/env python3
"""Independent source-duration/silence and visible-prefix checks."""
import gzip,hashlib,json,sys
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.causal_attack_examples import next_attack_examples
from training.causal_tie_attacks import causal_tie_attacks
from training.staff_notation_observer import read_staff_export
from training.tied_notation import resolve_ties

def main():
 source=ROOT/'training/research-archives/principal-execution-v162/op50/principal.tsv';streams,_,_=read_staff_export(source);events=streams[0];out=next_attack_examples(events,'BeethovenLv:Op50:all-arrangements');rows=out['rows'];assert len(rows)==851
 resolved,_=resolve_ties(events);notes=[e for e in resolved if e['kind']=='note'];assert len(notes)==852
 key=lambda e:(Q(e['onset_quarters']),Q(e['grace_offset_quarters']))
 durations=0;timings=0;trace=causal_tie_attacks(events)['trace']
 for index,row in enumerate(rows):
  current,target=notes[index:index+2]
  assert row['target']['pitch']==target['pitch_midi']
  assert Q(row['target']['notated_total_tied_duration_quarters'])==Q(target['duration_quarters']);durations+=1
  original_current=trace[row['source_current_index']]
  prefix=[e for e in events if key(e)<=key(original_current)];visible=causal_tie_attacks(prefix)['tokens'][-64:];assert visible==row['observed']
  if row['target_timing'] is not None:
   t=row['target_timing'];delta=Q(target['onset_quarters'])-Q(current['onset_quarters']);silence=delta-Q(current['duration_quarters'])
   assert silence>=0;assert Q(t['next_attack_onset_delta_quarters'])==delta;assert Q(t['intervening_notated_silence_quarters'])==silence;timings+=1
 archive=ROOT/'training/research-archives/attack-examples-v166';archive.mkdir(exist_ok=True);payload=archive/'candidates.json.gz';payload.write_bytes(gzip.compress(json.dumps(out,separators=(',',':')).encode(),mtime=0))
 report=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),candidate_sha256=hashlib.sha256(payload.read_bytes()).hexdigest(),candidate_rows=len(rows),target_duration_cross_checks=durations,ordinary_timing_cross_checks=timings,event_prefix_checks=len(rows),statuses=dict(Counter(r['status'] for r in rows)),real_positive_silence_rows=sum(r['target_timing'] is not None and Q(r['target_timing']['intervening_notated_silence_quarters'])>0 for r in rows),raw_source_preserved=out['raw_events']==events,training_ready=False,optimizer_updates=0,models_queried=0,installed=False,scope='Research candidates only. New input/target schema, not compatible with old nine-feature learner. Grace performed timing and canonical split clearance remain pending.')
 (ROOT/'training/reports/attack-examples-v166.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
