#!/usr/bin/env python3
"""Paired raw-feedback screen + genuine held-work pitch/rhythm; no re-ranking."""
import gzip,hashlib,importlib.util,json,sys
from pathlib import Path
from collections import Counter
from fractions import Fraction as Q
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.causal_phrase_auxiliary import CausalPhraseModel
from training.observed_attack_progress import ObservedProgressModel
from training.visible_current_note import visible_history,visible_vector
from training.persistent_attack_memory import completed_features

def score(p):
 diffs=[b-a for a,b in zip(p,p[1:])]
 return dict(same8=any(len(set(p[i:i+8]))==1 for i in range(len(p)-7)),alternating8=any(len(set(p[i:i+8]))==2 and all(p[j]==p[j-2] for j in range(i+2,i+8)) for i in range(len(p)-7)),constant_interval8=any(diffs[i]!=0 and len(set(diffs[i:i+8]))==1 for i in range(len(diffs)-7)),same_direction12=any(all(d>0 for d in diffs[i:i+12]) or all(d<0 for d in diffs[i:i+12]) for i in range(len(diffs)-11)))
def load_model(seed,arm,protocol):
 model=CausalPhraseModel(len(protocol['durations']),len(protocol['waits']),len(protocol['deltas']))
 path=ROOT/f'training/research-archives/causal-phrase-v192/{arm}-{seed}-128.pt';model.load_state_dict(torch.load(path,weights_only=False)['model']);model.eval();return model,path

def main():
 torch.set_num_threads(1);trial=json.loads((ROOT/'training/reports/causal-phrase-v192.json').read_text());assert trial['complete'];vocab=json.loads((ROOT/'training/reports/observed-progress-v191-protocol.json').read_text());folder=ROOT/'training/research-archives/causal-phrase-v192'
 dev=next(x for x in json.loads(gzip.decompress((ROOT/'training/research-archives/cross-composer-v186/candidates.json.gz').read_bytes())) if x['split']=='development');history=visible_history(dev['raw_events']);n=len(dev['rows']);seq=completed_features(history[:n]);metadata=torch.tensor([visible_vector(e) for e in history[:n]])
 runs=[];raw={}
 for seed in (17,29):
  for arm in ('ordinary','future_aux'):
   model,path=load_model(seed,arm,vocab);data=json.loads(gzip.decompress((folder/f'{arm}-{seed}-rollouts.json.gz').read_bytes()));raw[(arm,seed)]=data
   with torch.no_grad():z=model.queries(seq,list(range(n)),metadata)
   metrics=[]
   for head,field,categories in [(0,'pitch',None),(2,'notated_total_tied_duration_quarters',vocab['durations']),(3,'intervening_notated_silence_quarters',vocab['waits']),(4,'next_attack_onset_delta_quarters',vocab['deltas'])]:
    ids=[];labels=[];unknown=Counter()
    for i,row in enumerate(dev['rows']):
     if head==0:label=row['target']['pitch']-history[i]['pitch']+127
     else:
      value=row['target'][field] if head==2 else None if row['target_timing'] is None else row['target_timing'][field]
      if value is None:continue
      if Q(value) not in [Q(x) for x in categories]:unknown[str(Q(value))]+=1;continue
      label=[Q(x) for x in categories].index(Q(value))
     ids.append(i);labels.append(label)
    labels=torch.tensor(labels);logits=z[head][ids]
    metrics.append(dict(head=head,covered=len(ids),total=n,accuracy=float((logits.argmax(-1)==labels).float().mean()),cross_entropy=float(F.cross_entropy(logits,labels)),unknown_categories=dict(unknown)))
   runs.append(dict(seed=seed,arm=arm,development=metrics,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
 paired=[]
 for seed in (17,29):
  a=raw[('ordinary',seed)]['after'];b=raw[('future_aux',seed)]['after'];assert [(x['line'],x['index']) for x in a]==[(x['line'],x['index']) for x in b]
  for x,y in zip(a,b):
   flags=[dict(complete48=len(r['pitches'])==48,stop=r['stop'],**score(r['pitches'])) for r in (x,y)]
   paired.append(dict(seed=seed,line=x['line'],index=x['index'],ordinary=flags[0],future_aux=flags[1]))
 summary={}
 for arm in ('ordinary','future_aux'):
  selected=[r[arm] for r in paired];both=[r[arm] for r in paired if r['ordinary']['complete48'] and r['future_aux']['complete48']]
  dev_runs=[r['development'] for r in runs if r['arm']==arm]
  summary[arm]=dict(probes=len(selected),completed48=sum(r['complete48'] for r in selected),stops=dict(Counter(r['stop'] for r in selected)),matched_complete=len(both),matched_flags={k:sum(r[k] for r in both) for k in ('same8','alternating8','constant_interval8','same_direction12')},all_flags={k:sum(r[k] for r in selected) for k in ('same8','alternating8','constant_interval8','same_direction12')},development_mean_accuracy={str(head):sum(next(x['accuracy'] for x in run if x['head']==head) for run in dev_runs)/len(dev_runs) for head in (0,2,3,4)})
 report=dict(new_optimizer_updates=trial['new_optimizer_updates'],runs=runs,paired_rollouts=paired,summary=summary,installed=False,promoted=False,music_quality_verified=False,scope='Fixed 28 TRAIN-source prefixes per seed,48 raw notes maximum. Paired completions reported to prevent early-invalid outputs appearing cured. Periodicity/direction flags are diagnostics, not universal composition prohibitions. One historical Grieg development work, not cross-style or listening acceptance. No output repairs.')
 (ROOT/'training/reports/causal-phrase-v192-evaluation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
