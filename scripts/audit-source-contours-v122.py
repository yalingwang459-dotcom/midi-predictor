#!/usr/bin/env python3
"""TRAIN-only source contour and actual matched-batch exposure audit."""
import hashlib,importlib.util,json,sys
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.fixed_size_batches import full_batches

def main():
 s=importlib.util.spec_from_file_location('train_contours122',ROOT/'scripts/train-complete-expansion-v121.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);rows,old,horn,_,new,*_=m.setup();cohorts={'old':old,'horn':horn,'complete':new};kind={i:k for k,v in cohorts.items() for i in v};record=[]
 for i,row in enumerate(rows):
  if i not in kind:continue
  pitches=[t['pitch'] for t in row['observed'] if t['pitch'] is not None];delta=row['target']['pitch']-pitches[-1];sign=1 if len(pitches)>1 and pitches[-1]>pitches[-2] else -1 if len(pitches)>1 and pitches[-1]<pitches[-2] else 0;run=0
  for a,b in zip(pitches[-2::-1],pitches[:0:-1]):
   if sign and (b-a)*sign in (1,2):run+=1
   else:break
  record.append((i,dict(cohort=kind[i],work=row['canonical_work'],source_target_delta=delta,observed_direction=sign,observed_same_direction_second_intervals=run)))
 records=dict(record)
 def count(ids):
  steps=Counter();tails={str(n):Counter() for n in [2,4,8,16]};works=Counter();groups=Counter()
  for i in ids:
   q=records[i];d=q['source_target_delta'];steps[str(d)]+=1;works[q['work']]+=1;groups[q['cohort']]+=1
   for n in [2,4,8,16]:
    if q['observed_same_direction_second_intervals']>=n:
     label='continues_same_direction_second' if d*q['observed_direction'] in (1,2) else 'same_pitch' if d==0 else 'opposite_direction' if d*q['observed_direction']<0 else 'same_direction_larger_interval';tails[str(n)][label]+=1
  return dict(n=sum(steps.values()),cohort_exposures=dict(groups),work_exposures=dict(works),target_interval_histogram=dict(sorted(steps.items(),key=lambda x:int(x[0]))),source_successors_after_observed_step_runs={n:dict(c) for n,c in tails.items()})
 source={k:count(v) for k,v in cohorts.items()};exposures=[]
 for seed in [17,29]:
  for variant in ['control','expanded']:
   ids=[];digest=hashlib.sha256()
   for (_,a),(_,b),(_,c) in zip(full_batches(old,seed,512,48),full_batches(horn,seed+100000,512,48),full_batches(new if variant=='expanded' else old+horn,seed+200000,512,32)):
    batch=a+b+c;digest.update(json.dumps(batch,separators=(',',':')).encode()+b'\n');ids.extend(batch)
   report=json.loads((ROOT/'training/reports/complete-expansion-v121-training.json').read_text());arm=next(a for a in report['results'] if a['seed']==seed and a['variant']==variant);assert digest.hexdigest()==arm['schedule_sha256'];exposures.append(dict(seed=seed,variant=variant,schedule_sha256=digest.hexdigest(),**count(ids)))
 (ROOT/'training/reports/source-contours-v122.json').write_text(json.dumps(dict(scope='TRAIN-only source-defined attack deltas; overlapping source windows and repeated exposures, never independent works or aesthetic labels. Source direction runs count one/two-semitone steps of the same sign across observed silence; no source note rewritten or synthetic turn labels. Descriptive audit after v121, not a training objective or heldout-based reweighting.',source_positions=source,actual_training_exposures=exposures,models_loaded=False,optimizer_updates=0,installed=False),indent=2)+'\n')
 print(json.dumps(source['complete']['source_successors_after_observed_step_runs'],indent=2))
if __name__=='__main__':main()
