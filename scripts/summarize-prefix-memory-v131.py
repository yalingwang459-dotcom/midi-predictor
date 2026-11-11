#!/usr/bin/env python3
"""Paired fixed-final cases, no seed/checkpoint selection."""
import json,sys
from fractions import Fraction
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.attack_rollout_diagnostics import diagnose

def flags(case):
 d=diagnose(case['events']);run=best=0;previous=None
 for e in case['events']:
  run=run+1 if e['pitch']==previous and Fraction(e['wait_quarters'])==0 else 1;best=max(best,run);previous=e['pitch']
 return dict(uninterrupted_same24=best>=24,same24=d['longest_same_pitch_run']>=24,cycles24=any(c['maximum_full_repetitions']*c['period_attacks']>=24 for c in d['pitch_cycles']),bound=d['physical_midi_bound_attacks']>0,directional24=d['longest_stepwise_same_direction_notes']>=24)
def main():
 r=json.loads((ROOT/'training/reports/prefix-memory-v131-training.json').read_text());assert r['complete'];results=[]
 for seed in [17,29]:
  a,b=[a['curve'][-1] for a in r['results'] if a['seed']==seed];paired={key:dict(resolved=[],persistent=[],introduced=[],neither=[]) for key in ['same24','uninterrupted_same24','cycles24','bound','directional24']}
  for left,right in zip(a['cases96'],b['cases96']):
   assert left['roster_index']==right['roster_index'];fa,fb=flags(left),flags(right)
   for key in paired:
    bucket='persistent' if fa[key] and fb[key] else 'resolved' if fa[key] else 'introduced' if fb[key] else 'neither';paired[key][bucket].append(left['roster_index'])
  results.append(dict(seed=seed,paired_final_cases=paired))
 (ROOT/'training/reports/prefix-memory-v131-paired.json').write_text(json.dumps(dict(scope='Post-training descriptive final512pairing token-control vs history, both seeds. Uninterrupted same24 additionally requires zero waits between equal attacks; a descriptive clarification, not a new tuned primary score. No checkpoint/seed selection or threshold fitting. Reused regression, not musicality.',results=results,installed=False),indent=2)+'\n')
 for a in results:print(a['seed'],{k:{n:len(v) for n,v in d.items()} for k,d in a['paired_final_cases'].items()})
if __name__=='__main__':main()
