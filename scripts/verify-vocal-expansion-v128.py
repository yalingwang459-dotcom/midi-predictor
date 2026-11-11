#!/usr/bin/env python3
"""Check all milestones and replay each final half from its full optimizer state."""
import gzip,hashlib,importlib.util,io,json,sys
from collections import Counter
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.register_written_attack import RegisterWrittenModel,batch,evaluate,rollout
from training.expanded_timing_heads import expand_model
from training.fixed_size_batches import full_batches

def sha(b):return hashlib.sha256(b).hexdigest()
def mod(n,p):
 s=importlib.util.spec_from_file_location(n,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);t=mod('train125verify','scripts/train-vocal-expansion-v128.py');rows,old,horn,val,new,views,timings,states,roster,ds,ws,nd,nw,hashes,vocals=t.setup();path=ROOT/'training/reports/vocal-expansion-v128-training.json';r=json.loads(path.read_text());assert r['complete'] and r['optimizer_updates']==2048;p=r['protocol'];assert json.loads((ROOT/'training/reports/vocal-expansion-v128-protocol.json').read_text())==p;assert p['source_hashes']==hashes;pool=[]
 for i in old:
  ps=[token['pitch'] for token in rows[i]['observed'] if token['pitch'] is not None];run=0
  for pitch in reversed(ps):
   if pitch!=ps[-1]:break
   run+=1
  if run>=3:pool.append(i)
 assert pool==p['pool_indices'] and len(pool)==141;assert vocals==p['purcell_indices'] and len(vocals)==168;vocal_set=set(vocals);old_set=set(old);horn_set=set(horn);long=[]
 for i in vocals:
  ps=[a['pitch'] for a in rows[i]['observed'] if a['pitch'] is not None];run=0
  for pitch in reversed(ps):
   if pitch!=ps[-1]:break
   run+=1
  if run>=8:long.append(i)
 assert len(long)==6
 remainder=[i for i in old if i not in set(pool)];dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)};fresh=mod('fresh_verify125','scripts/evaluate-future-attacks-v113.py');fr,rr,fv,ft,fs=fresh.prepare();stats=t.summary;assert [(a['seed'],a['variant']) for a in r['results']]==[(s,v) for s in [17,29] for v in ['existing_source','plus_purcell']];verified=[];native_replays=0;short_replays=0
 for arm in r['results']:
  seed=arm['seed'];variant=arm['variant'];points={a['updates']:a for a in arm['curve']};assert list(points)==[0,256,512];parent=next(a for a in p['parents'] if a['seed']==seed);parentfile=ROOT/parent['weight_path'];assert sha(parentfile.read_bytes())==parent['weight_sha256'];initial=expand_model(load_file(str(parentfile)),ds,ws,nd,nw).state_dict();common=list(zip(full_batches(old,seed,512,32),full_batches(horn,seed+100000,512,32),full_batches(new,seed+200000,512,32),full_batches(pool,seed+300000,512,16)));supp=list(full_batches(old+horn+new if variant=='existing_source' else vocals,seed+400000,512,16));digest=hashlib.sha256();common_digest=hashlib.sha256();source_counts=Counter();cp256=None
  for step in range(513):
   if step in points:
    point=points[step];assert point['schedule_sha256']==digest.hexdigest() and point['common_schedule_sha256']==common_digest.hexdigest();file=ROOT/point['weight_path'];assert sha(file.read_bytes())==point['weight_sha256'];weights=load_file(str(file));m=RegisterWrittenModel(len(nd),len(nw));m.load_state_dict(weights);m.eval();raw=gzip.decompress((ROOT/point['resume_archive']).read_bytes());assert sha(raw)==point['resume_uncompressed_sha256'];cp=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False);assert cp['updates']==step and cp['seed']==seed and cp['variant']==variant and cp['protocol']==p;assert all(torch.equal(v,cp['model'][k]) for k,v in weights.items());assert all(int(s['step'])==step for s in cp['optimizer']['state'].values())
    if step==0:assert not cp['optimizer']['state'] and all(torch.equal(v,initial[k]) for k,v in weights.items())
    if step==256:cp256=cp
    details=[];conf=Counter()
    with torch.no_grad():
     x,n,y,anchors=batch(rows,pool,views,dv,wv);z=m(x,n)[0];classes=torch.arange(255)[None,:];z=z.masked_fill((anchors[:,None]+classes-127<0)|(anchors[:,None]+classes-127>127),-1e9);modes=(z.argmax(-1)-127).tolist()
     for i,mode in zip(pool,modes):
      delta=rows[i]['target']['pitch']-rows[i]['observed'][-1]['pitch'];details.append(dict(record_index=i,target_delta=delta,mode_delta=mode));conf[('repeat' if delta==0 else 'exit')+' -> '+('repeat' if mode==0 else 'exit')]+=1
    assert point['pool']['details']==details and point['pool']['confusion']==dict(conf);assert evaluate(m,rows,pool,views,dv,wv)==point['pool']['source_metrics']
    for ids,name in [(remainder,'old_train_remainder'),(horn,'horn_train'),(new,'complete_train'),(val,'old_validation')]:assert evaluate(m,rows,ids,views,dv,wv)==point[name]
    assert evaluate(m,rows,vocals,views,dv,wv)==point['purcell'];assert evaluate(m,rows,long,views,dv,wv)==point['purcell_long']['source_metrics'];long_modes=[]
    with torch.no_grad():
     x,n,y,anchors=batch(rows,long,views,dv,wv);logits=m(x,n)[0];cl=torch.arange(255)[None,:];logits=logits.masked_fill((anchors[:,None]+cl-127<0)|(anchors[:,None]+cl-127>127),-1e9);long_modes=(logits.argmax(-1)-127).tolist()
    assert long_modes==[d['mode_delta'] for d in point['purcell_long']['details']]
    assert evaluate(m,fr,list(range(len(fr))),fv,dv,wv)==point['reserved_source'];assert stats(point['cases96'])==point['summary96'];short=[dict(c,events=c['events'][:32],stopped=c['stopped'] if len(c['events'])<32 else None) for c in point['cases96']];assert stats(short)==point['summary32']
    for k in [0,10,20]:
     i=rr[k]['record_index'];out=rollout(m,fr[i],ft[i],fs[i],nd,nw,True,96);assert out['events']==point['cases96'][k]['events'] and out['stopped']==point['cases96'][k]['stopped'];native_replays+=1
     if step==512:
      out=rollout(m,fr[i],ft[i],fs[i],nd,nw,True,32);assert out['events']==short[k]['events'] and out['stopped']==short[k]['stopped'];short_replays+=1
   if step<512:
    (_,a),(_,b),(_,c),(_,d)=common[step];_,e=supp[step];ids=a+b+c+d+e;assert len(ids)==128 and len(a)==len(b)==len(c)==32 and len(d)==len(e)==16;digest.update(json.dumps(ids,separators=(',',':')).encode()+b'\n');common_digest.update(json.dumps(a+b+c+d,separators=(',',':')).encode()+b'\n');source_counts.update(old=len(a)+len(d),horn=len(b),complete=len(c));source_counts.update('supplement_'+('purcell' if i in vocal_set else 'old' if i in old_set else 'horn' if i in horn_set else 'complete') for i in e)
  m=RegisterWrittenModel(len(nd),len(nw));m.load_state_dict(cp256['model']);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01);opt.load_state_dict(cp256['optimizer'])
  for step in range(256,512):
   (_,a),(_,b),(_,c),(_,d)=common[step];_,e=supp[step];m.train();x,n,y,anchors=batch(rows,a+b+c+d+e,views,dv,wv);heads=m(x,n);classes=torch.arange(255)[None,:];heads[0]=heads[0].masked_fill((anchors[:,None]+classes-127<0)|(anchors[:,None]+classes-127>127),-1e9);loss=sum((1 if k==0 else .3)*F.cross_entropy(h,y[:,k]) for k,h in enumerate(heads));opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
  final=load_file(str(ROOT/points[512]['weight_path']));assert all(torch.equal(v,final[k]) for k,v in m.state_dict().items());finalcp=torch.load(io.BytesIO(gzip.decompress((ROOT/points[512]['resume_archive']).read_bytes())),map_location='cpu',weights_only=False)
  for k,state in opt.state_dict()['state'].items():
   for field,value in state.items():assert torch.equal(value,finalcp['optimizer']['state'][k][field])
  verified.append(dict(seed=seed,variant=variant,exact_updates_replayed_from256=256,cohort_exposures=dict(source_counts)));print('VERIFIED',seed,variant,flush=True)
 for seed in [17,29]:
  a,b=[a for a in r['results'] if a['seed']==seed];assert all(x['common_schedule_sha256']==y['common_schedule_sha256'] for x,y in zip(a['curve'],b['curve']))
 (ROOT/'training/reports/vocal-expansion-v128-verification.json').write_text(json.dumps(dict(all_checks_passed=True,training_report_sha256=sha(path.read_bytes()),results=verified,native96_cold_replays=native_replays,native32_cold_replays=short_replays,all_source_metrics_and_pool_modes_checked=True,all_fixed_checkpoints_preserved=True,optimizer_updates_in_trial=2048,installed=False),indent=2)+'\n')
if __name__=='__main__':main()
