#!/usr/bin/env python3
"""Verify cached CE identity and independent ranking-loss optimizer replay."""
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
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);t=mod('verify130base','scripts/train-source-ranking-v130.py');rows,old,horn,val,new,views,_,_,_,ds,ws,nd,nw,hashes,vocals=t.setup();file=ROOT/'training/reports/source-ranking-v130-training.json';r=json.loads(file.read_text());p=r['protocol'];assert r['complete'] and r['optimizer_updates']==1024;assert json.loads((ROOT/'training/reports/source-ranking-v130-protocol.json').read_text())==p;assert p['rank_coefficient']==.2 and p['rank_margin']==.5 and p['source_hashes']==hashes;cachefile=ROOT/'training/reports/vocal-expansion-v128-training.json';assert sha(cachefile.read_bytes())==p['cached_control_report_sha256'];cache=json.loads(cachefile.read_text());cachedverify=json.loads((ROOT/'training/reports/vocal-expansion-v128-verification.json').read_text());assert cachedverify['all_checks_passed'] and cachedverify['training_report_sha256']==p['cached_control_report_sha256'];pool=[];long=[]
 for ids,threshold,out in [(old,3,pool),(vocals,8,long)]:
  for i in ids:
   ps=[a['pitch'] for a in rows[i]['observed'] if a['pitch'] is not None];run=0
   for pitch in reversed(ps):
    if pitch!=ps[-1]:break
    run+=1
   if run>=threshold:out.append(i)
 assert pool==p['pool_indices'] and vocals==p['purcell_indices'] and len(pool)==141 and len(long)==6;remainder=[i for i in old if i not in set(pool)];dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)};fresh=mod('fresh_verify130','scripts/evaluate-future-attacks-v113.py');fr,rr,fv,ft,fs=fresh.prepare();assert [(a['seed'],a['variant']) for a in r['results']]==[(s,v) for s in [17,29] for v in ['ce_cached','ce_rank']];verified=[];replays96=replays32=0
 for seed in [17,29]:
  control,arm=[a for a in r['results'] if a['seed']==seed];source=next(a for a in cache['results'] if a['seed']==seed and a['variant']=='plus_purcell');assert control['curve']==source['curve'] and control['new_optimizer_updates']==0 and arm['new_optimizer_updates']==512;parent=next(a for a in p['parents'] if a['seed']==seed);path=ROOT/parent['weight_path'];assert sha(path.read_bytes())==parent['weight_sha256'];initial=expand_model(load_file(str(path)),ds,ws,nd,nw).state_dict();common=list(zip(full_batches(old,seed,512,32),full_batches(horn,seed+100000,512,32),full_batches(new,seed+200000,512,32),full_batches(pool,seed+300000,512,16)));supp=list(full_batches(vocals,seed+400000,512,16));digest=hashlib.sha256();common_digest=hashlib.sha256();points={a['updates']:a for a in arm['curve']};assert list(points)==[0,256,512];cp256=None
  for step in range(513):
   if step in points:
    point=points[step];cached=next(a for a in source['curve'] if a['updates']==step);assert point['schedule_sha256']==digest.hexdigest()==cached['schedule_sha256'] and point['common_schedule_sha256']==common_digest.hexdigest()==cached['common_schedule_sha256'];path=ROOT/point['weight_path'];assert sha(path.read_bytes())==point['weight_sha256'];weights=load_file(str(path));raw=gzip.decompress((ROOT/point['resume_archive']).read_bytes());assert sha(raw)==point['resume_uncompressed_sha256'];cp=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False);assert cp['updates']==step and cp['seed']==seed and cp['variant']=='ce_rank' and cp['protocol']==p;assert all(torch.equal(v,cp['model'][k]) for k,v in weights.items());assert all(int(v['step'])==step for v in cp['optimizer']['state'].values())
    if step==0:assert all(torch.equal(v,initial[k]) for k,v in weights.items()) and point['weight_sha256']==cached['weight_sha256']
    if step==256:cp256=cp
    model=RegisterWrittenModel(len(nd),len(nw));model.load_state_dict(weights);model.eval()
    for ids,key in [(pool,'pool'),(long,'purcell_long')]:
     assert evaluate(model,rows,ids,views,dv,wv)==point[key]['source_metrics'];x,n,y,anchors=batch(rows,ids,views,dv,wv)
     with torch.no_grad():
      logits=model(x,n)[0];cl=torch.arange(255)[None,:];logits=logits.masked_fill((anchors[:,None]+cl-127<0)|(anchors[:,None]+cl-127>127),-1e9);pred=(logits.argmax(-1)-127).tolist()
     expected=[dict(record_index=i,target_delta=rows[i]['target']['pitch']-rows[i]['observed'][-1]['pitch'],mode_delta=mode) for i,mode in zip(ids,pred)];assert point[key]['details']==expected;conf=Counter(('repeat' if d['target_delta']==0 else 'exit')+' -> '+('repeat' if d['mode_delta']==0 else 'exit') for d in expected);assert point[key]['confusion']==dict(conf)
    for ids,key in [(remainder,'old_train_remainder'),(horn,'horn_train'),(new,'complete_train'),(vocals,'purcell'),(val,'old_validation')]:assert evaluate(model,rows,ids,views,dv,wv)==point[key]
    assert evaluate(model,fr,list(range(len(fr))),fv,dv,wv)==point['reserved_source'];assert t.summary(point['cases96'])==point['summary96'];short=[dict(c,events=c['events'][:32],stopped=c['stopped'] if len(c['events'])<32 else None) for c in point['cases96']];assert t.summary(short)==point['summary32']
    for k in [0,10,20]:
     i=rr[k]['record_index'];out=rollout(model,fr[i],ft[i],fs[i],nd,nw,True,96);assert out['events']==point['cases96'][k]['events'] and out['stopped']==point['cases96'][k]['stopped'];replays96+=1
     if step==512:
      out=rollout(model,fr[i],ft[i],fs[i],nd,nw,True,32);assert out['events']==short[k]['events'] and out['stopped']==short[k]['stopped'];replays32+=1
   if step<512:
    (_,a),(_,b),(_,c),(_,d)=common[step];_,e=supp[step];digest.update(json.dumps(a+b+c+d+e,separators=(',',':')).encode()+b'\n');common_digest.update(json.dumps(a+b+c+d,separators=(',',':')).encode()+b'\n')
  model=RegisterWrittenModel(len(nd),len(nw));model.load_state_dict(cp256['model']);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01);opt.load_state_dict(cp256['optimizer'])
  for step in range(256,512):
   (_,a),(_,b),(_,c),(_,d)=common[step];_,e=supp[step];model.train();x,n,y,anchors=batch(rows,a+b+c+d+e,views,dv,wv);heads=model(x,n);cl=torch.arange(255)[None,:];heads[0]=heads[0].masked_fill((anchors[:,None]+cl-127<0)|(anchors[:,None]+cl-127>127),-1e9);base=sum((1 if k==0 else .3)*F.cross_entropy(h,y[:,k]) for k,h in enumerate(heads));correct=heads[0][torch.arange(len(y)),y[:,0]];wrong=heads[0].clone();wrong[torch.arange(len(y)),y[:,0]]=float('-inf');ranking=F.softplus(.5+wrong.max(-1).values-correct).mean();loss=base+.2*ranking;opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
  final=load_file(str(ROOT/points[512]['weight_path']));assert all(torch.equal(v,final[k]) for k,v in model.state_dict().items());finalcp=torch.load(io.BytesIO(gzip.decompress((ROOT/points[512]['resume_archive']).read_bytes())),map_location='cpu',weights_only=False)
  for k,state in opt.state_dict()['state'].items():
   for field,value in state.items():assert torch.equal(value,finalcp['optimizer']['state'][k][field])
  verified.append(dict(seed=seed,exact_rank_updates_replayed=256,cached_ce_all_points_identical=True));print('VERIFIED',seed,flush=True)
 (ROOT/'training/reports/source-ranking-v130-verification.json').write_text(json.dumps(dict(all_checks_passed=True,training_report_sha256=sha(file.read_bytes()),results=verified,native96_cold_replays=replays96,native32_cold_replays=replays32,all_source_metrics_and_rank_schedules_checked=True,new_optimizer_updates_in_trial=1024,installed=False),indent=2)+'\n')
if __name__=='__main__':main()
