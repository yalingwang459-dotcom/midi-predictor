#!/usr/bin/env python3
"""Describe every residual and introduced directional failure, with no generated labels."""
import gzip,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
manifest=json.loads((ROOT/'training/reports/frozen-residuals-v134.json').read_text());raw=gzip.decompress((ROOT/manifest['archive_path']).read_bytes());assert hashlib.sha256(raw).hexdigest()==manifest['uncompressed_sha256'];r=json.loads(raw);outputs=[]
for seed in (17,29):
 joint=next(a for a in r['results'] if a['seed']==seed and a['variant']=='joint');frozen=next(a for a in r['results'] if a['seed']==seed and a['variant']=='frozen');residuals=[];introduced=[]
 for left,right in zip(joint['cases'],frozen['cases']):
  assert left['roster_index']==right['roster_index']
  def markers(case,kind):
   run=case[kind];steps=sorted({1,run['start_step'],run['confirmed_step']})
   return [case['steps'][s-1] for s in steps]
  if right['same24']:
   residuals.append(dict(roster_index=right['roster_index'],work=right['work'],run=right['same24'],joint_run=left['same24'],source_first=right['source_fed32'][0],first_pitch_mismatch=right['first_source_pitch_mismatch_within32'],first_rhythm_mismatch=right['first_source_rhythm_mismatch_within32'],markers=markers(right,'same24'),source32_modes=[s['mode_delta'] for s in right['source_fed32']],source32_targets=[s['target_delta'] for s in right['source_fed32']]))
  if right['directional24'] and not left['directional24']:
   introduced.append(dict(roster_index=right['roster_index'],work=right['work'],run=right['directional24'],first_pitch_mismatch=right['first_source_pitch_mismatch_within32'],first_rhythm_mismatch=right['first_source_rhythm_mismatch_within32'],markers=markers(right,'directional24')))
 outputs.append(dict(seed=seed,residual_same24=residuals,introduced_directional24=introduced))
summary=dict(scope='All3frozen same24residuals and all10introduced directional24cases, not a favorable witness subset. source32labels belong to actual source histories only. Markers preserve whole-input hashes/motion/probabilities/exact TRAIN support; no source successor is donated to a generated context.',archive_uncompressed_sha256=manifest['uncompressed_sha256'],results=outputs,optimizer_updates=0,installed=False)
(ROOT/'training/reports/frozen-residuals-v134-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
for a in outputs:
 for c in a['residual_same24']:
  print('RESIDUAL',a['seed'],c['roster_index'],c['work'],c['run'],'source_first',(c['source_first']['target_delta'],c['source_first']['mode_delta']),'first_mismatch',c['first_pitch_mismatch'],c['first_rhythm_mismatch'])
  for m in c['markers']:print('MARKER',m['step'],m['observed_motion'],'repeat_prob',m['repeat_probability'],'margin',m['top2_logit_margin'],'exact TRAIN matches',m['exact_train_matches'])
 for c in a['introduced_directional24']:print('INTRODUCED DIRECTION',a['seed'],c['roster_index'],c['run'],'first_mismatch',c['first_pitch_mismatch'],c['first_rhythm_mismatch'])
