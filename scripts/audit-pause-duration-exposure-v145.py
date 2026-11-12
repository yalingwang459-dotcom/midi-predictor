#!/usr/bin/env python3
"""Posthoc factual TRAIN exposure contingencies for the source pause hypothesis."""
import hashlib,importlib.util,json,sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.fixed_size_batches import full_batches
from training.transition_replay import replay_batch

def mod(n,p):
 s=importlib.util.spec_from_file_location(n,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def summary(rows,ids):
 out={}
 for i in ids:
  r=rows[i];duration=str(Fraction(r['observed'][-1]['written_duration_quarters']));wait=sum((Fraction(t['written_duration_quarters']) for t in r['target_intervening_timing']),Fraction(0));v=out.setdefault(duration,dict(n=0,positive_wait=0,works=set(),pause_works=set()))
  v['n']+=1;v['positive_wait']+=wait>0;v['works'].add(r['canonical_work'])
  if wait>0:v['pause_works'].add(r['canonical_work'])
 return {d:dict(n=v['n'],positive_wait=v['positive_wait'],positive_wait_fraction=v['positive_wait']/v['n'],work_count=len(v['works']),pause_work_count=len(v['pause_works'])) for d,v in out.items()}

def main():
 rows,old,horn,val,new,_,_,_,_,_,_,_,_,hashes,vocals=mod('duration_exposure145','scripts/train-prefix-memory-v131.py').setup();train=old+horn+new+vocals
 rp=ROOT/'training/reports/transition-replay-v144-training.json';report=json.loads(rp.read_text());assert report['complete'] and report['protocol']['source_hashes']==hashes;protocol=report['protocol'];control=json.loads((ROOT/protocol['matched_control_path']).read_text());pool=json.loads((ROOT/'training/reports/prefix-memory-v131-training.json').read_text())['protocol']['pool_indices'];results=[]
 for seed in [17,29]:
  background=list(zip(full_batches(old,seed,512,32),full_batches(horn,seed+100000,512,32),full_batches(new,seed+200000,512,32),full_batches(pool,seed+300000,512,16),full_batches(vocals,seed+400000,512,16)));waits=list(full_batches(protocol['silence_indices'],seed+900000,512,16));changes=list(full_batches(protocol['duration_change_indices'],seed+1000000,512,16))
  for arm in ['control','replay']:
   ids=[];digest=hashlib.sha256()
   for step,parts in enumerate(background):
    batch=[i for _,values in parts for i in values]
    if arm=='replay':batch=replay_batch(batch,waits[step][1],changes[step][1])
    ids.extend(batch);digest.update(json.dumps(batch,separators=(',',':')).encode()+b'\n')
   point=next(a for a in (control if arm=='control' else report)['results'] if a['seed']==seed)['curve'][-1];assert digest.hexdigest()==point['schedule_sha256'];results.append(dict(arm=arm,seed=seed,schedule_sha256=digest.hexdigest(),last_duration=summary(rows,ids)))
 out=dict(scope='Posthoc TRAIN/old-validation factual last-duration and next-silence contingency. Actual source schedules hash-checked. This diagnoses a possible cue/domain-prior shortcut, not a causal intervention or desired rhythm rule. No source targets assigned to altered histories. No optimizer, inference changes or new source.',source_hashes=hashes,training_report_sha256=hashlib.sha256(rp.read_bytes()).hexdigest(),unique_train=summary(rows,train),old_validation=summary(rows,val),actual_training_exposures=results,optimizer_updates=0,installed=False)
 p=ROOT/'training/reports/pause-duration-exposure-v145.json'
 if '--verify' in sys.argv:assert json.loads(p.read_text())==out;print('EXACT EXPOSURE RECOMPUTATION',flush=True)
 else:assert not p.exists();p.write_text(json.dumps(out,indent=2)+'\n')
 for label,values in [('unique TRAIN',out['unique_train']),('old validation',out['old_validation'])]+[(f'{r["arm"]}{r["seed"]}',r['last_duration']) for r in results]:print(label,{d:values.get(d) for d in ['1/4','1/2','1','2']},flush=True)
if __name__=='__main__':main()
