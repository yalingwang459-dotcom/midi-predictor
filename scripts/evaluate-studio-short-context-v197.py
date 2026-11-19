#!/usr/bin/env python3
"""Explicit failure-aware, per-seed gates; no promotion by update count."""
import json,sys
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_training_gate import evaluate_gate
from training.studio_task_learning import sha

def main():
 pp=ROOT/'training/reports/studio-short-context-v197-protocol.json';p=json.loads(pp.read_text());r=json.loads((ROOT/'training/reports/studio-short-context-v197.json').read_text());assert r['complete'] and r['protocol_sha256']==sha(pp)
 results=[];summary={}
 for seed in p['seeds']:
  control=next(x for x in r['results'] if x['seed']==seed and x['arm']=='full_history');candidate=next(x for x in r['results'] if x['seed']==seed and x['arm']=='mixed_history');gate=evaluate_gate(control,candidate,p['gates']);results.append(dict(seed=seed,gate=gate));print('GATE',seed,json.dumps(gate),flush=True)
 for arm in p['arms']:
  runs=[x for x in r['results'] if x['arm']==arm];sketches=[x for run in runs for x in run['final']['sketches']];dev=[x for run in runs for x in run['final']['development'] if x['requested_length'] in p['gates']['dev_lengths']];baseline=[x for run in runs for x in run['initial']['development'] if x['requested_length'] in p['gates']['dev_lengths']]
  summary[arm]=dict(sketch_probes=len(sketches),complete24=sum(x['complete24'] for x in sketches),flags={key:sum(x[key] for x in sketches) for key in ('same4','same8','alternating8','constant_interval8','same_direction12')},stops=dict(Counter(x['stop'] for x in sketches)),dev_short_mean_accuracy={str(k):sum(next(h['accuracy'] for h in x['heads'] if h['head']==k) for x in dev)/len(dev) for k in (0,2,4)},dev_short_pitch_CE=sum(next(h['cross_entropy'] for h in x['heads'] if h['head']==0) for x in dev)/len(dev),parent_dev_short_pitch_CE=sum(next(h['cross_entropy'] for h in x['heads'] if h['head']==0) for x in baseline)/len(baseline),mean_source={key:sum(run['final']['source'][key] for run in runs)/len(runs) for key in ('pitch_accuracy','repeat_accuracy','change_accuracy')})
 pilot_pass=all(x['gate']['pilot_effective'] for x in results)
 result=dict(complete=True,new_optimizer_updates=r['new_optimizer_updates'],protocol_sha256=sha(pp),per_seed=results,summary=summary,pilot_screen_passed=pilot_pass,training_activity_verified_separately=True,accepted_as_musically_effective=False,music_quality_verified=False,promoted=False,installed=False,scope='Primary per-seed gates frozen before training. Additional conservative no-op/benefit check rejects identical outputs or negligible numerical drift; no criterion relaxed after outcomes. All synthetic sketches already reused in v195, Grieg119positions historically reused development; not blind cross-style/listening evidence. Same outputs/fewer loop flags alone not accepted musicality; no runtime caps or edited notes.')
 (ROOT/'training/reports/studio-short-context-v197-evaluation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(summary,indent=2));print('PILOT_SCREEN_PASSED',pilot_pass,'MUSIC_QUALITY_VERIFIED',False)
if __name__=='__main__':main()
