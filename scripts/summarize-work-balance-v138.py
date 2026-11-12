#!/usr/bin/env python3
"""All fixed work-balance outcomes and all four work fits."""
import importlib.util,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
s=importlib.util.spec_from_file_location('flags138',ROOT/'scripts/summarize-prefix-memory-v131.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
r=json.loads((ROOT/'training/reports/work-balance-v138-training.json').read_text());assert r['complete'];ref=json.loads((ROOT/r['protocol']['reference_path']).read_text());results=[]
for arm in r['results']:
 seed=arm['seed'];control=next(a for a in ref['results'] if a['seed']==seed and a['variant']=='wide');left,right=control['curve'][-1],arm['curve'][-1]
 paired={k:dict(resolved=[],persistent=[],introduced=[],neither=[]) for k in ('same24','cycles24','bound','directional24')}
 for a,b in zip(left['cases96'],right['cases96']):
  assert a['roster_index']==b['roster_index'];fa,fb=m.flags(a),m.flags(b)
  for key,d in paired.items():d['persistent' if fa[key] and fb[key] else 'resolved' if fa[key] else 'introduced' if fb[key] else 'neither'].append(a['roster_index'])
 fit={name:{k:v['pitch_correct']/v['n'] for k,v in p['complete_train']['per_work'].items()} for name,p in [('position',left),('balanced',right)]}
 results.append(dict(seed=seed,control_summary=left['summary96'],balanced_summary=right['summary96'],paired=paired,complete_work_pitch_accuracy=fit,complete_work_macro_pitch_accuracy={name:sum(d.values())/len(d) for name,d in fit.items()}));print(results[-1])
(ROOT/'training/reports/work-balance-v138-paired.json').write_text(json.dumps(dict(scope='Both fixed512finals/all raw cases, same architecture/init/budget/source labels. Only complete32sampling changes and domain exposures deliberately change. No seed/checkpoint selection, no claim0/60same24proves universal resolution or musicality.',results=results,installed=False),indent=2)+'\n')
