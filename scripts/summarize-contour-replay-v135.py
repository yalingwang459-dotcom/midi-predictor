#!/usr/bin/env python3
"""Report all fixed outcomes and true long-source category retention, no seed selection."""
import gzip,hashlib,importlib.util,json,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.source_motion_categories import motion_category
s=importlib.util.spec_from_file_location('flags135',ROOT/'scripts/summarize-prefix-memory-v131.py');flags=importlib.util.module_from_spec(s);s.loader.exec_module(flags)
r=json.loads((ROOT/'training/reports/contour-replay-v135-training.json').read_text());assert r['complete'];p=r['protocol'];ref=json.loads((ROOT/p['reference_path']).read_text())
manifest=json.loads((ROOT/'training/reports/frozen-residuals-v134.json').read_text());raw=gzip.decompress((ROOT/manifest['archive_path']).read_bytes());assert hashlib.sha256(raw).hexdigest()==manifest['uncompressed_sha256'];audit=json.loads(raw)
ids=sum([p['contour_indices'][k] for k in ('old','horn','complete')],[])
results=[]
for arm in r['results']:
 seed=arm['seed'];control=next(a for a in ref['results'] if a['seed']==seed)
 source={d['record_index']:d for d in next(a for a in audit['results'] if a['seed']==seed and a['variant']=='frozen')['source_details']}
 def categories(details):
  actual=Counter();predicted=Counter();confusion=Counter();exact=Counter();count=Counter()
  assert len(details)==262 and {d['record_index'] for d in details}==set(ids)
  for d in details:
   original=source[d['record_index']];assert d['target_delta']==original['target_delta']
   direction=original['motion']['direction'];truth=motion_category(d['target_delta'],direction);mode=motion_category(d['mode_delta'],direction)
   actual[truth]+=1;predicted[mode]+=1;confusion[truth+' -> '+mode]+=1;count[truth]+=1;exact[truth]+=d['mode_delta']==d['target_delta']
  return dict(n=262,actual=dict(actual),predicted=dict(predicted),confusion=dict(confusion),exact_pitch_by_actual_category=dict(exact),actual_category_counts=dict(count))
 paired={k:dict(resolved=[],persistent=[],introduced=[],neither=[]) for k in ('same24','cycles24','bound','directional24')}
 a,b=control['curve'][-1],arm['curve'][-1]
 for left,right in zip(a['cases96'],b['cases96']):
  assert left['roster_index']==right['roster_index'];fa,fb=flags.flags(left),flags.flags(right)
  for key,d in paired.items():d['persistent' if fa[key] and fb[key] else 'resolved' if fa[key] else 'introduced' if fb[key] else 'neither'].append(left['roster_index'])
 result=dict(seed=seed,cached_control_summary=a['summary96'],contour_replay_summary=b['summary96'],cached_control_contours=categories([source[i] for i in ids]),contour_curve=[dict(updates=q['updates'],source_metrics=q['contours']['source_metrics'],categories=categories(q['contours']['details'])) for q in arm['curve']],paired=paired)
 results.append(result);print('FINAL',seed,a['summary96'],b['summary96']);print('PAIRED',seed,{k:{v:len(ix) for v,ix in d.items()} for k,d in paired.items()});print('SOURCE',seed,result['contour_curve'][-1]['categories'])
report=dict(scope='Both fixed512finals/all0,256,512source points. Cached v133control source categories from already verified v134full128batch audit; new subset262metrics independently checked. Category recognition is not exact pitch or music quality. No generated-state source labels, checkpoint selection, or installer.',results=results,installed=False)
(ROOT/'training/reports/contour-replay-v135-paired.json').write_text(json.dumps(report,indent=2)+'\n')
