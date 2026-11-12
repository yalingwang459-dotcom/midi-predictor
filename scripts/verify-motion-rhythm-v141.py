#!/usr/bin/env python3
"""Independently crosscheck source audit using model training-label tensors."""
import hashlib,importlib.util,json,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.register_written_attack import batch
from training.fixed_size_batches import full_batches

def main():
 spec=importlib.util.spec_from_file_location('verify_source141',ROOT/'scripts/train-prefix-memory-v131.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 rows,old,horn,val,new,views,_,_,_,ds,ws,nd,nw,hashes,vocals=m.setup()
 path=ROOT/'training/reports/motion-rhythm-v141.json';report=json.loads(path.read_text());assert hashes==report['source_hashes']
 dv={d:i for i,d in enumerate(nd)};wv={w:i for i,w in enumerate(nw)}
 pool=json.loads((ROOT/'training/reports/prefix-memory-v131-training.json').read_text())['protocol']['pool_indices']
 cases=[('unique_train',old+horn+new+vocals,report['unique_train'])]
 for item in report['training_exposures']:
  seed=item['seed'];streams=[full_batches(v,seed+off,512,size) for v,off,size in [(old,0,32),(horn,100000,32),(new,200000,32),(pool,300000,16),(vocals,400000,16)]]
  ids=[];digest=hashlib.sha256()
  for packed in zip(*streams):
   chunk=[i for _,part in packed for i in part];ids+=chunk;digest.update(json.dumps(chunk,separators=(',',':')).encode()+b'\n')
  assert digest.hexdigest()==item['schedule_sha256'];cases.append((str(seed),ids,item['exposures']))
 for name,ids,expected in cases:
  pitch=Counter();duration=Counter();wait=Counter();joint=Counter()
  for start in range(0,len(ids),128):
   _,_,y,_=batch(rows,ids[start:start+128],views,dv,wv)
   for p,role,d,w in y.tolist():
    assert d>0 and w>0
    pitch[str(p-127)]+=1;duration[nd[d]]+=1;wait[nw[w]]+=1;joint[f'{nd[d]}|{nw[w]}']+=1
  for key,actual in [('pitch_delta',pitch),('duration',duration),('wait',wait),('duration_wait',joint)]:assert actual==Counter(expected[key])
  assert len(ids)==expected['n'];print('VERIFIED LABEL COUNTS',name,len(ids),flush=True)
 output=dict(all_checks_passed=True,report_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),label_occurrences_checked=sum(len(ids) for _,ids,_ in cases),scope='Independent model batch-label tensor comparison for pitch/duration/wait/joint histograms and training schedule hashes. Adjacent-duration-change count remains descriptive source arithmetic, not separately tensor tested.',installed=False)
 (ROOT/'training/reports/motion-rhythm-v141-verification.json').write_text(json.dumps(output,indent=2)+'\n')
if __name__=='__main__':main()
