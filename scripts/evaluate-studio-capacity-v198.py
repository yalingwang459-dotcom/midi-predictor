#!/usr/bin/env python3
"""Same failure/retention gates as v197, no best-seed or stopping-case selection."""
import json,sys
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_training_gate import evaluate_gate
from training.studio_task_learning import sha

def main():
 pp=ROOT/'training/reports/studio-capacity-v198-protocol.json';p=json.loads(pp.read_text());r=json.loads((ROOT/'training/reports/studio-capacity-v198.json').read_text());assert r['complete'] and r['protocol_sha256']==sha(pp);gates=[];summary={}
 for seed in p['seeds']:
  a=next(x for x in r['results'] if x['arm']=='control48' and x['seed']==seed);b=next(x for x in r['results'] if x['arm']=='grown128' and x['seed']==seed);initial_equal=[(x['case'],x['pitches'],x['stop']) for x in a['initial']['sketches']]==[(x['case'],x['pitches'],x['stop']) for x in b['initial']['sketches']];gate=evaluate_gate(a,b,p['gates']);gate['initial_all_sketch_behaviors_equal']=initial_equal;gate['pilot_effective']=gate['pilot_effective'] and initial_equal;gates.append(dict(seed=seed,gate=gate));print('GATE',seed,json.dumps(gate),flush=True)
 for arm in p['arms']:
  runs=[x for x in r['results'] if x['arm']==arm];sketches=[x for run in runs for x in run['final']['sketches']];dev=[x for run in runs for x in run['final']['development'] if x['requested_length'] in p['gates']['dev_lengths']]
  summary[arm]=dict(parameter_count=runs[0]['parameter_count'],sketch_probes=len(sketches),complete24=sum(x['complete24'] for x in sketches),flags={k:sum(x[k] for x in sketches) for k in ('same4','same8','alternating8','constant_interval8','same_direction12')},stops=dict(Counter(x['stop'] for x in sketches)),dev_short_mean_accuracy={str(k):sum(next(h['accuracy'] for h in x['heads'] if h['head']==k) for x in dev)/len(dev) for k in (0,2,4)},dev_short_pitch_CE=sum(next(h['cross_entropy'] for h in x['heads'] if h['head']==0) for x in dev)/len(dev),mean_source={key:sum(run['final']['source'][key] for run in runs)/len(runs) for key in ('pitch_accuracy','repeat_accuracy','change_accuracy')})
 report=dict(complete=True,new_optimizer_updates=r['new_optimizer_updates'],protocol_sha256=sha(pp),per_seed=gates,summary=summary,pilot_screen_passed=all(x['gate']['pilot_effective'] for x in gates),accepted_as_musically_effective=False,music_quality_verified=False,promoted=False,installed=False,scope='Matched seeded48vs128GRU size continuation, same source IDs/MIDI observation/mixed history/decoder, all fixed final checkpoints. Gate pass is technical pilot only, not style/listening acceptance. No forced repeats/exits, hidden clipping, seed choice or updated Studio.')
 (ROOT/'training/reports/studio-capacity-v198-evaluation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(summary,indent=2));print('PILOT_SCREEN_PASSED',report['pilot_screen_passed'])
if __name__=='__main__':main()
