#!/usr/bin/env python3
"""Posthoc no-extra-code reference, not the primary parameter-matched comparison."""
import json,importlib.util,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
s=importlib.util.spec_from_file_location('flags136reference',ROOT/'scripts/summarize-prefix-memory-v131.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
r=json.loads((ROOT/'training/reports/relative-code-v136-training.json').read_text());old=json.loads((ROOT/'training/reports/frozen-prefix-v133-training.json').read_text());assert r['complete'];out=[]
for arm in [a for a in r['results'] if a['variant']=='wide']:
 seed=arm['seed'];control=next(a for a in old['results'] if a['seed']==seed);pairs={k:dict(resolved=[],persistent=[],introduced=[],neither=[]) for k in ('same24','cycles24','bound','directional24')}
 for left,right in zip(control['curve'][-1]['cases96'],arm['curve'][-1]['cases96']):
  assert left['roster_index']==right['roster_index'];fa,fb=m.flags(left),m.flags(right)
  for key,d in pairs.items():d['persistent' if fa[key] and fb[key] else 'resolved' if fa[key] else 'introduced' if fb[key] else 'neither'].append(left['roster_index'])
 out.append(dict(seed=seed,paired=pairs));print(seed,{k:{s:len(v) for s,v in d.items()} for k,d in pairs.items()})
(ROOT/'training/reports/relative-code-v136-reference.json').write_text(json.dumps(dict(scope='Posthoc descriptive v133no-extra-code vs v136wide, identical source schedule/init of original parameters but192extra trainable parameters plus coordinate pathway; NOT main equal-parameter encoding contrast. Not proof of geometry independent of extra capacity. No model/seed/checkpoint selection.',results=out,installed=False),indent=2)+'\n')
