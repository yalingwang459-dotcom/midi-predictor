#!/usr/bin/env python3
"""Post-training descriptive intervals, never used to tune or rank outputs."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
r=json.loads((ROOT/'training/reports/complete-expansion-v121-training.json').read_text());assert r['complete'];results=[]
for arm in r['results']:
 cases=[]
 for c in arm['cases96']:
  p=[x['pitch'] for x in c['events']];pairs=list(zip(p,p[1:]));cases.append(dict(roster_index=c['roster_index'],transitions=len(pairs),same=sum(a==b for a,b in pairs),minor_or_major_second=sum(abs(a-b) in (1,2) for a,b in pairs),unique_pitches=len(set(p))))
 results.append(dict(seed=arm['seed'],variant=arm['variant'],cases=cases,second_transition_fraction=sum(c['minor_or_major_second'] for c in cases)/sum(c['transitions'] for c in cases)))
(ROOT/'training/reports/complete-expansion-v121-interval-description.json').write_text(json.dumps(dict(posthoc_descriptive_only=True,used_for_training_or_selection=False,limits='Absolute semitone differences1or2; no key spelling or harmonic interpretation. Seconds can be musically legitimate. This fraction is not an aesthetic score or a diagnosis of all looping.',results=results),indent=2)+'\n')
