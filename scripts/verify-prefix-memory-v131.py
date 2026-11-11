#!/usr/bin/env python3
"""Checkpoint, source, tensor-copy, schedule and actual decoder verification."""
import gzip,hashlib,importlib.util,io,json,platform,sys,time,statistics
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.residual_prefix_memory import ResidualPrefixModel
from training.register_written_attack import RegisterWrittenModel,batch,evaluate,rollout
from training.expanded_timing_heads import expand_model
from training.fixed_size_batches import full_batches

def sha(b):return hashlib.sha256(b).hexdigest()
def mod(n,p):
 s=importlib.util.spec_from_file_location(n,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);t=mod('verify131data','scripts/train-prefix-memory-v131.py');rows,old,horn,val,new,views,_,_,_,ds,ws,nd,nw,hashes,vocals=t.setup();file=ROOT/'training/reports/prefix-memory-v131-training.json';r=json.loads(file.read_text());assert r['complete'] and r['optimizer_updates']==2048;p=r['protocol'];assert json.loads((ROOT/'training/reports/prefix-memory-v131-protocol.json').read_text())==p and p['source_hashes']==hashes;pool=[];long=[]
 for ids,n,out in [(old,3,pool),(vocals,8,long)]:
  for i in ids:
   ps=[x['pitch'] for x in rows[i]['observed'] if x['pitch'] is not None];run=0
   for pitch in reversed(ps):
    if pitch!=ps[-1]:break
    run+=1
   if run>=n:out.append(i)
 assert pool==p['pool_indices'] and vocals==p['purcell_indices'];remainder=[i for i in old if i not in set(pool)];dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)};cachefile=ROOT/'training/reports/vocal-expansion-v128-training.json';assert sha(cachefile.read_bytes())==p['cached_plain_gru_reference_sha256'];cache=json.loads(cachefile.read_text());fresh=mod('fresh_verify131','scripts/evaluate-future-attacks-v113.py');fr,rr,fv,ft,fs=fresh.prepare();stats=mod('stats_verify131','scripts/train-vocal-expansion-v128.py').summary;assert [(a['seed'],a['variant']) for a in r['results']]==[(s,v) for s in [17,29] for v in ['token','history']];verified=[];native=short=0;latency=[]
 for arm in r['results']:
  seed,variant=arm['seed'],arm['variant'];parent=next(a for a in p['parents'] if a['seed']==seed);parentfile=ROOT/parent['weight_path'];assert sha(parentfile.read_bytes())==parent['weight_sha256'];core=expand_model(load_file(str(parentfile)),ds,ws,nd,nw);initial=load_file(str(ROOT/f'training/research-archives/prefix-memory-v131/initial-seed{seed}.safetensors'));assert sha(save(initial))==arm['initial_state_sha256'];assert all(torch.equal(v,initial[k]) for k,v in core.state_dict().items());assert all(torch.count_nonzero(v)==0 for k,v in initial.items() if k.startswith('memory_heads.'));points={a['updates']:a for a in arm['curve']};assert list(points)==[0,256,512];reference=next(a for a in cache['results'] if a['seed']==seed and a['variant']=='plus_purcell');common=list(zip(full_batches(old,seed,512,32),full_batches(horn,seed+100000,512,32),full_batches(new,seed+200000,512,32),full_batches(pool,seed+300000,512,16)));supp=list(full_batches(vocals,seed+400000,512,16));digest=hashlib.sha256();common_digest=hashlib.sha256()
  for step in range(513):
   if step in points:
    point=points[step];ref=next(a for a in reference['curve'] if a['updates']==step);assert point['schedule_sha256']==digest.hexdigest()==ref['schedule_sha256'] and point['common_schedule_sha256']==common_digest.hexdigest()==ref['common_schedule_sha256'];path=ROOT/point['weight_path'];assert sha(path.read_bytes())==point['weight_sha256']
    with safe_open(str(path),framework='pt',device='cpu') as f:assert f.metadata()==dict(architecture='prefix-memory-v131',mode=variant)
    weights=load_file(str(path));model=ResidualPrefixModel(len(nd),len(nw),variant);model.load_state_dict(weights);model.eval();assert sum(x.numel() for x in model.parameters())==arm['parameters']==p['architecture']['parameters'];assert arm['parameters']*4<2*1024*1024;raw=gzip.decompress((ROOT/point['resume_archive']).read_bytes());assert sha(raw)==point['resume_uncompressed_sha256'];cp=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False);assert cp['updates']==step and cp['variant']==variant and cp['seed']==seed and cp['protocol']==p;assert all(torch.equal(v,cp['model'][k]) for k,v in weights.items());assert all(int(v['step'])==step for v in cp['optimizer']['state'].values())
    if step==0:
     assert all(torch.equal(v,initial[k]) for k,v in weights.items()) and not cp['optimizer']['state']
     with torch.no_grad():
      for ids in [old[:128],horn[:128],new[:128],vocals[:128],val[:128]]:
       x,n,_,_=batch(rows,ids,views,dv,wv)
       for a,b in zip(model(x,n),core(x,n)):assert torch.equal(a,b)
    for ids,key in [(pool,'pool'),(long,'purcell_long')]:
     assert evaluate(model,rows,ids,views,dv,wv)==point[key]['source_metrics'];x,n,y,anchors=batch(rows,ids,views,dv,wv)
     with torch.no_grad():
      z=model(x,n)[0];cl=torch.arange(255)[None,:];z=z.masked_fill((anchors[:,None]+cl-127<0)|(anchors[:,None]+cl-127>127),-1e9);pred=(z.argmax(-1)-127).tolist()
     assert pred==[d['mode_delta'] for d in point[key]['details']]
    # All final source metrics; intermediate old-validation and reserved-source metrics.
    for ids,key in [(val,'old_validation')]+([(remainder,'old_train_remainder'),(horn,'horn_train'),(new,'complete_train'),(vocals,'purcell')] if step==512 else []):assert evaluate(model,rows,ids,views,dv,wv)==point[key]
    assert evaluate(model,fr,list(range(len(fr))),fv,dv,wv)==point['reserved_source'];assert stats(point['cases96'])==point['summary96'];slices=[dict(c,events=c['events'][:32],stopped=c['stopped'] if len(c['events'])<32 else None) for c in point['cases96']];assert stats(slices)==point['summary32']
    for k in [0,10,20]:
     i=rr[k]['record_index'];out=rollout(model,fr[i],ft[i],fs[i],nd,nw,True,96);assert out['events']==point['cases96'][k]['events'] and out['stopped']==point['cases96'][k]['stopped'];native+=1
     if step==512:
      out=rollout(model,fr[i],ft[i],fs[i],nd,nw,True,32);assert out['events']==slices[k]['events'] and out['stopped']==slices[k]['stopped'];short+=1
    print('VERIFIED POINT',seed,variant,step,flush=True)
   if step<512:
    (_,a),(_,b),(_,c),(_,d)=common[step];_,e=supp[step];digest.update(json.dumps(a+b+c+d+e,separators=(',',':')).encode()+b'\n');common_digest.update(json.dumps(a+b+c+d,separators=(',',':')).encode()+b'\n')
  # Warm fixed64event tensor-forward timing; no encoding, IPC, audio or Mac claim.
  i=next(i for i in old if len(views[i])==64);x,n,_,_=batch(rows,[i],views,dv,wv);times=[]
  with torch.inference_mode():
   for _ in range(10):model(x,n)
   for _ in range(50):
    started=time.perf_counter();model(x,n);times.append((time.perf_counter()-started)*1000)
  latency.append(dict(seed=seed,variant=variant,context_events=64,median_ms=statistics.median(times),p95_ms=sorted(times)[47],parameter_bytes=arm['parameters']*4,weight_file_bytes=(ROOT/points[512]['weight_path']).stat().st_size));verified.append(dict(seed=seed,variant=variant,all_counters_archives_and_schedules=True,all_final_source_metrics=True));print('VERIFIED MODEL',seed,variant,flush=True)
 for seed in [17,29]:
  a,b=[a for a in r['results'] if a['seed']==seed];assert a['initial_state_sha256']==b['initial_state_sha256'] and a['parameters']==b['parameters'];assert all(x['schedule_sha256']==y['schedule_sha256'] for x,y in zip(a['curve'],b['curve']))
 out=dict(all_checks_passed=True,training_report_sha256=sha(file.read_bytes()),results=verified,native96_cold_replays=native,native32_cold_replays=short,optimizer_counters_verified=2048,optimizer_updates_replayed=0,limits='No complete or partial optimizer-training replay in this architecture audit. All checkpoint/counter/hash/schedule checks, source metrics and stated raw replays performed. Warm timings are Linux single-thread tensor only, not full request or minimum Mac certification.',timing=dict(machine=platform.machine(),torch_version=torch.__version__,threads=torch.get_num_threads(),results=latency),installed=False)
 (ROOT/'training/reports/prefix-memory-v131-verification.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
