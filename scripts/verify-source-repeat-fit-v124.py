#!/usr/bin/env python3
"""Cold source-fit model/optimizer replay and independent pool decisions."""
import gzip,hashlib,importlib.util,io,json,sys
from collections import Counter
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.register_written_attack import RegisterWrittenModel,batch,evaluate
from training.fixed_size_batches import full_batches

def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);spec=importlib.util.spec_from_file_location('fit124verify',ROOT/'scripts/fit-source-repeat-subset-v124.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base);rows,old,_,_,_,views,_,_,_,_,_,ds,ws,hashes=base.setup();file=ROOT/'training/reports/source-repeat-fit-v124-training.json';r=json.loads(file.read_text());assert r['complete'] and r['optimizer_updates']==1024;p=r['protocol'];pf=ROOT/'training/reports/source-repeat-fit-v124-protocol.json';assert json.loads(pf.read_text())==p and p['source_hashes']==hashes;pool=[]
 for i in old:
  ps=[t['pitch'] for t in rows[i]['observed'] if t['pitch'] is not None];run=0
  for pitch in reversed(ps):
   if pitch!=ps[-1]:break
   run+=1
  if run>=3:pool.append(i)
 assert pool==p['pool_indices'] and len(pool)==141;remainder=[i for i in old if i not in set(pool)];raw=gzip.decompress((ROOT/'training/research-archives/source-repeat-fit-v124/source-pool.jsonl.gz').read_bytes());assert sha(raw)==p['pool_uncompressed_sha256'];assert [json.loads(line) for line in raw.splitlines()]==[dict(record_index=i,row=rows[i]) for i in pool];dv={v:i for i,v in enumerate(ds)};wv={v:i for i,v in enumerate(ws)};verified=[];prior=json.loads((ROOT/'training/reports/learned-motion-v123-audit.json').read_text());assert [a['seed'] for a in r['results']]==[17,29]
 for arm,parent in zip(r['results'],p['parents']):
  seed=arm['seed'];assert seed==parent['seed'];points={a['updates']:a for a in arm['curve']};assert list(points)==[0,128,512];initial=load_file(str(ROOT/parent['weight_path']));assert sha((ROOT/parent['weight_path']).read_bytes())==parent['weight_sha256'];m=RegisterWrittenModel(len(ds),len(ws));m.load_state_dict(initial);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01);digest=hashlib.sha256();stream=iter(full_batches(pool,seed+124000,512,128))
  for step in range(513):
   if step in points:
    point=points[step];weight=ROOT/point['weight_path'];assert sha(weight.read_bytes())==point['weight_sha256'];stored=load_file(str(weight));assert all(torch.equal(t,stored[k]) for k,t in m.state_dict().items());assert digest.hexdigest()==point['schedule_sha256'];cpraw=gzip.decompress((ROOT/point['resume_archive']).read_bytes());assert sha(cpraw)==point['resume_uncompressed_sha256'];cp=torch.load(io.BytesIO(cpraw),map_location='cpu',weights_only=False);assert cp['updates']==step and cp['protocol']==p and cp['seed']==seed;assert all(torch.equal(t,cp['model'][k]) for k,t in stored.items());assert len(cp['optimizer']['state'])==len(opt.state_dict()['state'])
    for k,s in opt.state_dict()['state'].items():
     assert int(s['step'])==step
     for field,value in s.items():assert torch.equal(value,cp['optimizer']['state'][k][field])
    m.eval();x,n,y,anchor=batch(rows,pool,views,dv,wv)
    with torch.no_grad():
     z=m(x,n)[0];classes=torch.arange(255)[None,:];z=z.masked_fill((anchor[:,None]+classes-127<0)|(anchor[:,None]+classes-127>127),-1e9);pred=(z.argmax(-1)-127).tolist()
    details=[];conf=Counter()
    for i,mode in zip(pool,pred):
     target=rows[i]['target']['pitch']-rows[i]['observed'][-1]['pitch'];conf[('repeat' if target==0 else 'exit')+' -> '+('repeat' if mode==0 else 'exit')]+=1;details.append(dict(record_index=i,target_delta=target,mode_delta=mode))
    assert details==point['pool']['details'] and dict(conf)==point['pool']['confusion'];assert evaluate(m,rows,pool,views,dv,wv)==point['pool']['source_metrics'];assert evaluate(m,rows,remainder,views,dv,wv)==point['old_train_remainder']
    if step==0:
     before=next(a for a in prior['results'] if a['seed']==seed and a['variant']=='expanded');assert before['cohorts']['old']['equal']['3']['confusion']==dict(conf)
    print('VERIFIED',seed,step,flush=True)
   if step==512:break
   _,ids=next(stream);digest.update(json.dumps(ids,separators=(',',':')).encode()+b'\n');m.train();x,n,y,anchor=batch(rows,ids,views,dv,wv);heads=m(x,n);classes=torch.arange(255)[None,:];heads[0]=heads[0].masked_fill((anchor[:,None]+classes-127<0)|(anchor[:,None]+classes-127>127),-1e9);loss=sum((1 if k==0 else .3)*F.cross_entropy(head,y[:,k]) for k,head in enumerate(heads));opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
  verified.append(dict(seed=seed,full_optimizer_updates_replayed=512,checkpoints=[0,128,512]))
 (ROOT/'training/reports/source-repeat-fit-v124-verification.json').write_text(json.dumps(dict(all_checks_passed=True,training_report_sha256=sha(file.read_bytes()),results=verified,all_model_and_optimizer_tensors_exact=True,independent_source_decisions=2*3*141,optimizer_updates_in_diagnostic=1024,production_eligible=False,installed=False),indent=2)+'\n')
if __name__=='__main__':main()
