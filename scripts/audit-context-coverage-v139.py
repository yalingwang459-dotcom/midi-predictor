#!/usr/bin/env python3
"""Actual optimized source-context lengths versus one-note interface and reused roster."""
import hashlib,importlib.util,json,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.fixed_size_batches import full_batches

def mod(name,path):
 s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def sha(b):return hashlib.sha256(b).hexdigest()
def describe(lengths):
 counts=Counter(lengths);n=sum(counts.values())
 return dict(n=n,histogram={str(k):counts[k] for k in sorted(counts)},exact_one=counts[1],exact_one_fraction=counts[1]/n if n else None,full64=counts[64],full64_fraction=counts[64]/n if n else None,at_most={str(k):sum(v for length,v in counts.items() if length<=k) for k in (1,2,4,8,16,32,64)})

def main():
 data=mod('data_context139','scripts/train-prefix-memory-v131.py');rows,old,horn,val,new,views,_,_,_,ds,ws,nd,nw,hashes,vocals=data.setup();file=ROOT/'training/reports/work-contour-v139-training.json';r=json.loads(file.read_text());assert r['complete'];p=r['protocol'];assert hashes==p['source_hashes'];refs={}
 for name,item in p['references'].items():
  path=ROOT/item['path'];assert sha(path.read_bytes())==item['sha256'];refs[name]=json.loads(path.read_text())
 repeat=json.loads((ROOT/'training/reports/prefix-memory-v131-training.json').read_text())['protocol']['pool_indices']
 independent=mod('independent_context139','scripts/verify-work-balance-v138.py').independent_work_batches
 n=[len(row['observed']) for row in rows];attacks=[sum(t['pitch'] is not None for t in row['observed']) for row in rows];results=[]
 for seed in (17,29):
  ordinary=list(zip(full_batches(old,seed,512,32),full_batches(horn,seed+100000,512,32),full_batches(new,seed+200000,512,32),full_batches(repeat,seed+300000,512,16),full_batches(vocals,seed+400000,512,16)));balanced=independent(rows,new,seed+200000,512,32)
  contour={name:list(full_batches(p['contour_indices'][name],seed+offset,512,8)) for name,offset in [('old',500000),('horn',600000),('complete',700000)]}
  for cell in ('position','balanced','position_contour','balanced_contour'):
   ids=[];digest=hashlib.sha256()
   for step,packed in enumerate(ordinary):
    (_,a),(_,b),(_,c),(_,d),(_,e)=packed
    if cell.startswith('balanced'):c=balanced[step]
    batch=a+b+c+d+e
    if cell.endswith('contour'):batch=a[:24]+contour['old'][step][1]+b[:24]+contour['horn'][step][1]+c[:24]+contour['complete'][step][1]+d+e
    ids.extend(batch);digest.update(json.dumps(batch,separators=(',',':')).encode()+b'\n')
   if cell in ('position','balanced'):
    expected=next(a for a in refs[cell]['results'] if a['seed']==seed and (cell=='balanced' or a['variant']=='wide'))['curve'][-1]
   else:expected=next(a for a in r['results'] if a['seed']==seed and a['variant']==cell)['curve'][-1]
   assert len(ids)==65536 and digest.hexdigest()==expected['schedule_sha256']
   result=dict(seed=seed,cell=cell,schedule_sha256=digest.hexdigest(),notated_event_context=describe(n[i] for i in ids),pitched_attack_context=describe(attacks[i] for i in ids));results.append(result);print(seed,cell,'one-event',result['notated_event_context']['exact_one'],'one-attack',result['pitched_attack_context']['exact_one'],'full64',result['notated_event_context']['full64'],flush=True)
 fresh=mod('fresh_context139','scripts/evaluate-future-attacks-v113.py');fr,rr,_,_,_=fresh.prepare();roster=[fr[a['record_index']] for a in rr]
 train=old+horn+new+vocals
 out=dict(scope='Posthoc context-length coverage audit, no targets/inference/optimization. Actual optimized65536source exposures per cached/new model reconstructed and full hashes verified. Counts include overlapping source windows; not new notes or pieces. One-note cold diagnosis has no unique correct target; length imbalance is a hypothesis, not a sole-cause proof.',source_hashes=hashes,training_report_sha256=sha(file.read_bytes()),unique_train_positions=dict(notated_event_context=describe(n[i] for i in train),pitched_attack_context=describe(attacks[i] for i in train)),actual_training_exposures=results,reused30prefix_roster=dict(notated_event_context=describe(len(row['observed']) for row in roster),pitched_attack_context=describe(sum(t['pitch'] is not None for t in row['observed']) for row in roster)),optimizer_updates=0,installed=False)
 (ROOT/'training/reports/work-contour-v139-context-coverage.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
