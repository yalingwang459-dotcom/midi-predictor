#!/usr/bin/env python3
"""All fixed encoding finals and both seeds; no seed/checkpoint selection."""
import importlib.util,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
s=importlib.util.spec_from_file_location('flags136',ROOT/'scripts/summarize-prefix-memory-v131.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
r=json.loads((ROOT/'training/reports/relative-code-v136-training.json').read_text());assert r['complete'];results=[]
for seed in (17,29):
 arms={a['variant']:a for a in r['results'] if a['seed']==seed};a,b=[arms[v]['curve'][-1] for v in ('wide','octave')]
 assert arms['wide']['initial_state_sha256']==arms['octave']['initial_state_sha256']
 paired={k:dict(resolved=[],persistent=[],introduced=[],neither=[]) for k in ('same24','cycles24','bound','directional24')}
 for left,right in zip(a['cases96'],b['cases96']):
  assert left['roster_index']==right['roster_index'];fa,fb=m.flags(left),m.flags(right)
  for key,d in paired.items():d['persistent' if fa[key] and fb[key] else 'resolved' if fa[key] else 'introduced' if fb[key] else 'neither'].append(left['roster_index'])
 curves={}
 for variant,arm in arms.items():
  curves[variant]=[]
  for p in arm['curve']:
   details=p['purcell_long']['details'];exit_exact=sum(d['mode_delta']==d['target_delta'] for d in details if d['target_delta']!=0);repeat_exact=sum(d['mode_delta']==d['target_delta'] for d in details if d['target_delta']==0)
   curves[variant].append(dict(updates=p['updates'],source_exit_exact=exit_exact,source_repeat_exact=repeat_exact,source_joint_accuracy=p['purcell_long']['source_metrics']['joint_accuracy'],summary96=p['summary96'],source_fit={k:p[k]['pitch_accuracy'] for k in ('old_train_remainder','horn_train','complete_train','purcell','old_validation','reserved_source')}))
  print('FINAL',seed,variant,curves[variant][-1])
 results.append(dict(seed=seed,curves=curves,paired=paired));print('PAIRED',seed,{k:{s:len(v) for s,v in d.items()} for k,d in paired.items()})
report=dict(scope='Main comparison: both NEW equal-parameter code projections, wide256period vs octave12period, all fixed checkpoints/both seeds. Original numeric channels retained. Aux code information/geometry differ; not universal proof of chroma efficacy. Source exactness is not musicality. No candidate switching, seed/checkpoint selection or production promotion.',results=results,installed=False)
(ROOT/'training/reports/relative-code-v136-paired.json').write_text(json.dumps(report,indent=2)+'\n')
