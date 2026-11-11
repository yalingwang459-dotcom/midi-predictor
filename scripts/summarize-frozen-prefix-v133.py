#!/usr/bin/env python3
"""All fixed finals and paired raw cases; no best checkpoint selection."""
import importlib.util,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('paired133',ROOT/'scripts/summarize-prefix-memory-v131.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
r=json.loads((ROOT/'training/reports/frozen-prefix-v133-training.json').read_text());assert r['complete']
ref=json.loads((ROOT/r['protocol']['reference_path']).read_text());results=[]
for arm in r['results']:
 seed=arm['seed'];control=next(a for a in ref['results'] if a['seed']==seed and a['variant']=='history');a,b=control['curve'][-1],arm['curve'][-1]
 paired={key:dict(resolved=[],persistent=[],introduced=[],neither=[]) for key in ('same24','cycles24','bound','directional24')}
 for left,right in zip(a['cases96'],b['cases96']):
  assert left['roster_index']==right['roster_index'];fa,fb=m.flags(left),m.flags(right)
  for key,p in paired.items():
   bucket='persistent' if fa[key] and fb[key] else 'resolved' if fa[key] else 'introduced' if fb[key] else 'neither';p[bucket].append(left['roster_index'])
 result=dict(seed=seed,cached_joint_summary=a['summary96'],frozen_summary=b['summary96'],paired=paired)
 results.append(result);print(result)
report=dict(scope='Cached v131joint-history vs v133frozen-core, all fixed512finals. Same total architecture/init/source budget, deliberately fewer trainable parameters. Reused regression not musicality.',results=results,installed=False)
(ROOT/'training/reports/frozen-prefix-v133-paired.json').write_text(json.dumps(report,indent=2)+'\n')
