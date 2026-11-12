#!/usr/bin/env python3
"""Descriptive source/exposure audit; no optimization, rule or fabricated targets."""
import hashlib,importlib.util,json,sys
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.fixed_size_batches import full_batches

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 spec=importlib.util.spec_from_file_location('source141',ROOT/'scripts/train-prefix-memory-v131.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 rows,old,horn,val,new,views,_,_,_,ds,ws,nd,nw,hashes,vocals=m.setup()
 parent=ROOT/'training/reports/context-suffix-v140-training.json';r=json.loads(parent.read_text());assert r['complete'] and hashes==r['protocol']['source_hashes']
 pool=json.loads((ROOT/'training/reports/prefix-memory-v131-training.json').read_text())['protocol']['pool_indices']
 def summarize(ids):
  pitch=Counter();duration=Counter();wait=Counter();joint=Counter();changed=rest=0
  for i in ids:
   row=rows[i];anchor=row['observed'][-1];target=row['target'];delta=target['pitch']-anchor['pitch'];d=target['written_duration_quarters'];w=str(sum((Fraction(t['written_duration_quarters']) for t in row['target_intervening_timing']),Fraction(0)))
   pitch[str(delta)]+=1;duration[d]+=1;wait[w]+=1;joint[f'{d}|{w}']+=1;changed+=Fraction(d)!=Fraction(anchor['written_duration_quarters']);rest+=Fraction(w)>0
  n=sum(duration.values());return dict(n=n,pitch_delta=dict(pitch),duration=dict(duration),wait=dict(wait),duration_wait=dict(joint),same_pitch=pitch['0'],one_two_semitone=sum(pitch[str(d)] for d in [-2,-1,1,2]),larger_interval=sum(v for k,v in pitch.items() if abs(int(k))>2),duration_changed_from_last=changed,positive_wait=rest,half_quarter_no_wait=joint['1/2|0'])
 cohorts=dict(old=old,horn=horn,complete=new,purcell=vocals)
 results=[]
 for seed in (17,29):
  streams=[full_batches(v,seed+off,512,size) for v,off,size in [(old,0,32),(horn,100000,32),(new,200000,32),(pool,300000,16),(vocals,400000,16)]]
  ids=[];digest=hashlib.sha256()
  for packed in zip(*streams):
   batch=sum((v[1] for v in packed),[]);ids.extend(batch);digest.update(json.dumps(batch,separators=(',',':')).encode()+b'\n')
  arm=next(a for a in r['results'] if a['seed']==seed);assert digest.hexdigest()==arm['curve'][-1]['schedule_sha256']
  results.append(dict(seed=seed,schedule_sha256=digest.hexdigest(),exposures=summarize(ids)))
 out=dict(experiment='v141 source next-event motion/rhythm audit',parent_sha256=sha(parent),source_hashes=hashes,cohorts={k:summarize(v) for k,v in cohorts.items()},unique_train=summarize(old+horn+new+vocals),training_exposures=results,generated_reference='context-suffix-v140-motion-rhythm.json',scope='Descriptive overlapping source positions/exposures, not independent phrases, causal proof, musicality targets or desired leap/rhythm quotas. No new source, future input, inference changes or optimizer updates.',optimizer_updates=0,installed=False)
 p=ROOT/'training/reports/motion-rhythm-v141.json';assert not p.exists();p.write_text(json.dumps(out,indent=2)+'\n')
 for name,v in [('unique_train',out['unique_train'])]+[(f'seed{x["seed"]}',x['exposures']) for x in results]:print(name,{k:v[k] for k in ['n','same_pitch','one_two_semitone','larger_interval','duration_changed_from_last','positive_wait','half_quarter_no_wait']},flush=True)
if __name__=='__main__':main()
