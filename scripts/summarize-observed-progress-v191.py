#!/usr/bin/env python3
"""Source retention and paired raw feedback summary, no acceptance by count alone."""
import gzip,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def cycle(p):return any(len(set(p[j:j+8]))==2 and all(p[k]==p[k-2] for k in range(j+2,j+8)) for j in range(len(p)-7))
def source_scores(metrics):
 allcorrect=sum(round(x['pitch_accuracy']*x['rows']) for x in metrics['source']);poolcorrect=metrics['real_exit_exact_pitch']+metrics['genuine_extension_exact_pitch'];n=sum(x['rows'] for x in metrics['source'])-876;assert n==4389
 return dict(non_aba_exact_pitch=allcorrect-poolcorrect,non_aba_positions=n,real_exit_exact_pitch=metrics['real_exit_exact_pitch'],real_exit_positions=757,real_exit_wrong_B=metrics['real_exit_wrongly_returning_B'],genuine_extension_exact_pitch=metrics['genuine_extension_exact_pitch'],genuine_extension_positions=119)
def main():
 trial=json.loads((ROOT/'training/reports/observed-progress-v191.json').read_text());dev=json.loads((ROOT/'training/reports/development-v191.json').read_text());folder=ROOT/'training/research-archives/observed-progress-v191';arms={};paired={}
 for arm in ('control','observed_count'):
  runs=[x for x in trial['results'] if x['arm']==arm];initial=[source_scores(r['curve'][0]['metrics']) for r in runs];final=[source_scores(r['curve'][-1]['metrics']) for r in runs];scores=[x for x in dev['results'] if x['arm']==arm]
  arms[arm]=dict(source_initial=initial,source_final=final,development_pitch_accuracy=sum(r['heads'][0]['accuracy'] for r in scores)/2,development_pitch_cross_entropy=sum(r['heads'][0]['cross_entropy'] for r in scores)/2,op50_feedback={k:sum(r['op50_reused_feedback'].get(k,0) for r in runs) for k in runs[0]['op50_reused_feedback'] if k!='stops'})
 for domain,suffix in [('op50','feedback'),('other_sources','other-feedback')]:
  matched=0;counts=[0,0];changes=dict(resolved=[],introduced=[],retained_cycle=[],neither_cycle=[])
  for seed in (17,29):
   groups=[json.loads(gzip.decompress((folder/f'{arm}-{seed}-{suffix}.json.gz').read_bytes())) for arm in ('control','observed_count')];assert len(groups[0])==len(groups[1])
   for x,y in zip(*groups):
    assert (x.get('line'),x['candidate_index'])==(y.get('line'),y['candidate_index'])
    if min(len(x['events']),len(y['events']))<160:continue
    matched+=1;flags=[cycle([e['pitch'] for e in r['events']][:160]) for r in (x,y)]
    for k,flag in enumerate(flags):counts[k]+=flag
    state='retained_cycle' if all(flags) else ('resolved' if flags[0] else ('introduced' if flags[1] else 'neither_cycle'));changes[state].append(dict(seed=seed,line=x.get('line','op50'),candidate_index=x['candidate_index']))
  paired[domain]=dict(both_complete160=matched,control_cycle8=counts[0],observed_count_cycle8=counts[1],changes=changes)
 result=dict(arms=arms,matched_complete=paired,new_optimizer_updates=1024,musicity_verified=False,promoted=False,scope='Same normal source IDs,query-only observed-count cue,real source ABA/4389nonABA retention,one reused prospective development work and raw probes. No future length,phrase labels or output rules. No style-wide/listening claim.')
 (ROOT/'training/reports/observed-progress-v191-summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
