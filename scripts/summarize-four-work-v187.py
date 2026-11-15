#!/usr/bin/env python3
"""Descriptive paired diagnostics, never a musicality acceptance gate."""
import gzip,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def cycle(p):return any(len(set(p[j:j+8]))==2 and all(p[k]==p[k-2] for k in range(j+2,j+8)) for j in range(len(p)-7))
def main():
 trial=json.loads((ROOT/'training/reports/four-work-v187.json').read_text());dev=json.loads((ROOT/'training/reports/development-v187.json').read_text());folder=ROOT/'training/research-archives/four-work-v187';arms={};paired={}
 for arm in ('two_works','four_works'):
  runs=[r for r in trial['results'] if r['arm']==arm];scores=[r for r in dev['results'] if r['arm']==arm]
  byline={}
  for index in range(7):
   values=[r['curve'][-1]['metrics'][index] for r in runs];byline[values[0]['line']]=sum(x['pitch_accuracy'] for x in values)/2
  feedback={key:sum(r['op50_reused_feedback'].get(key,0) for r in runs) for key in runs[0]['op50_reused_feedback'] if key!='stops'}
  arms[arm]=dict(source_fit_pitch_accuracy=byline,grieg_development_pitch_accuracy=sum(r['heads'][0]['accuracy'] for r in scores)/2,grieg_development_pitch_cross_entropy=sum(r['heads'][0]['cross_entropy'] for r in scores)/2,op50_feedback=feedback)
 for domain,suffix in [('op50','feedback'),('other_sources','other-feedback')]:
  matched=0;counts=[0,0]
  for seed in (17,29):
   pairs=[json.loads(gzip.decompress((folder/f'{arm}-{seed}-{suffix}.json.gz').read_bytes())) for arm in ('two_works','four_works')]
   assert len(pairs[0])==len(pairs[1])
   for x,y in zip(*pairs):
    assert (x.get('line'),x['candidate_index'])==(y.get('line'),y['candidate_index'])
    if min(len(x['events']),len(y['events']))<160:continue
    matched+=1
    for k,r in enumerate((x,y)):counts[k]+=cycle([e['pitch'] for e in r['events']][:160])
  paired[domain]=dict(both_complete160=matched,two_work_cycle8=counts[0],four_work_cycle8=counts[1])
 result=dict(arms=arms,matched_complete=paired,new_optimizer_updates=1024,musicity_verified=False,promoted=False,scope='Descriptive TRAIN fit, one prospective reused development work and reused feedback probes. No style-wide or aesthetic certification. Different source exposure and compute cost remain explicit in protocol.')
 (ROOT/'training/reports/four-work-v187-summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
