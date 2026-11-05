#!/usr/bin/env python3
"""Describe frozen raw rollouts, without correction, retries or seed selection."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def summary(events):
 pitches=[e['pitch'] for e in events];best=run=0;previous=None
 for pitch in pitches:
  run=run+1 if pitch==previous else 1;best=max(best,run);previous=pitch
 tokens=[(e['pitch'],e['role'],e['written_duration_quarters'],e['wait_quarters']) for e in events];cycles=[]
 for period in range(2,9):
  count=best_span=0
  for i,t in enumerate(tokens):
   count=count+1 if i>=period and t==tokens[i-period] else 0;best_span=max(best_span,count)
  cycles.append(dict(period_attacks=period,maximum_full_repetitions=(best_span+period)//period if best_span else 1))
 return dict(longest_same_pitch_run=best,exact_event_cycles=cycles)
def main():
 path=ROOT/'training/reports/written-attacks-v91-training.json';r=json.loads(path.read_text())
 for model in r['results']:
  for case in model['rollouts']:case['unmodified_event_diagnostics']=summary(case['events'])
  model['rollout_exact_cycle3']=sum(any(c['maximum_full_repetitions']>=3 for c in x['unmodified_event_diagnostics']['exact_event_cycles']) for x in model['rollouts'])
  model['decision']='FAILED_AUTOREGRESSIVE_LOOP_GATE_NO_PROMOTION' if model['rollout_same24'] or model['rollout_exact_cycle3'] else 'NOT_MUSIC_APPROVED'
 r['decision']='NO_PROMOTION_ALL_FOUR_MODELS_FAIL_LOOP_DIAGNOSTICS';path.write_text(json.dumps(r,indent=2)+'\n')
 print([(m['seed'],m['variant'],m['rollout_same24'],m['rollout_exact_cycle3']) for m in r['results']])
if __name__=='__main__':main()
