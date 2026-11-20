#!/usr/bin/env python3
"""Replay current sparse coverage and locate first trajectory diagnostic flags."""
import json,sys
from collections import Counter
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import LENGTHS,load_candidates,flags,sha

def main():
 train,_,_=load_candidates(ROOT);works={}
 for i,line in enumerate(train):works.setdefault(line['work'],[]).append(i)
 results=[]
 for seed in (17,29):
  g=torch.Generator().manual_seed(201000+seed);requested=Counter();actual=Counter()
  for _ in range(512):
   for work in sorted(works):
    choices=works[work];li=choices[int(torch.randint(len(choices),(1,),generator=g))];ids=torch.randint(len(train[li]['targets']),(12,),generator=g).tolist();lengths=[LENGTHS[k] for k in torch.randint(len(LENGTHS),(12,),generator=g).tolist()]
    for index,length in zip(ids,lengths):requested[str(length)]+=1;actual[str(min(index+1,length))]+=1
  ck=torch.load(ROOT/f'training/research-archives/studio-repertoire-v206/old_only-{seed}-512.pt',weights_only=False);assert torch.equal(g.get_state(),ck['generator']);results.append(dict(seed=seed,queries=sum(requested.values()),requested=dict(requested),actual=dict(actual),actual_nonrequested_lengths=sum(n for k,n in actual.items() if int(k) not in LENGTHS)))
 traces=[]
 for report in ('studio-repertoire-v206','studio-mixture-v207','studio-ranking-v209'):
  path=ROOT/f'training/reports/{report}.json';r=json.loads(path.read_text())
  for run in r['runs']:
   for case in run['final']['sketches']:
    for flag in ('same4','same8','alternating8','constant_interval8','same_direction12'):
     if not case[flag]:continue
     for stop in range(1,len(case['pitches'])+1):
      if flags(case['pitches'][:stop])[flag]:traces.append(dict(report=report,seed=run['seed'],arm=run['arm'],case=case['case'],flag=flag,first_flag_end=stop,observed_before_output=len(case['prefix'])+stop-1,within_requested_max=len(case['prefix'])+stop-1<=max(LENGTHS)));break
 out=dict(new_optimizer_updates=0,training_coverage=results,first_flags=traces,all24step_probe_inputs_within_max_requested_history=all(len(case['prefix'])+23<=max(LENGTHS) for report in ('studio-repertoire-v206','studio-mixture-v207','studio-ranking-v209') for run in json.loads((ROOT/f'training/reports/{report}.json').read_text())['runs'] for case in run['final']['sketches']),scope='Actual available lengths differ from requested due to source-prefix capping. Missing intermediate lengths are not absent, only less exposed. First diagnostic end is not the first aesthetically bad output or proof of a causal length effect. v156already tested dense lengths on older input/models with negative results. Current24step failure is not evidence that runtime history exceeds the maximum32training request; no training or model repair here.');(ROOT/'training/reports/studio-lengths-v210-audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(results,indent=2));print('All input lengths within32',out['all24step_probe_inputs_within_max_requested_history'])
if __name__=='__main__':main()
