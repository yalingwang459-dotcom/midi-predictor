#!/usr/bin/env python3
"""Verify matched relative-pitch code models, full schedules and all four half-replays."""
import gzip, hashlib, importlib.util, io, json, sys, time, statistics, platform
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import load_file,save
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.relative_pitch_code import RelativePitchCodeModel
from training.register_written_attack import batch,evaluate,rollout
from training.relative_written_attack import masked_heads
from training.fixed_size_batches import full_batches

def mod(name,path):
 s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def sha(b):return hashlib.sha256(b).hexdigest()
def equal(a,b):
 if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
 if isinstance(a,dict):return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
 if isinstance(a,(tuple,list)):return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
 return a==b

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 file=ROOT/'training/reports/relative-code-v136-training.json';r=json.loads(file.read_text());assert r['complete'] and r['optimizer_updates']==2048;p=r['protocol']
 assert p==json.loads((ROOT/'training/reports/relative-code-v136-protocol.json').read_text())
 refpath=ROOT/p['reference_path'];assert sha(refpath.read_bytes())==p['reference_sha256'];ref=json.loads(refpath.read_text())
 data=mod('data_verify136','scripts/train-prefix-memory-v131.py')
 rows,old,horn,val,new,views,_,_,_,ds,ws,nd,nw,hashes,vocals=data.setup();assert hashes==p['source_hashes'] and nd==p['durations'] and nw==p['waits']
 base_ref=json.loads((ROOT/'training/reports/prefix-memory-v131-training.json').read_text());pool=base_ref['protocol']['pool_indices'];remaining=[i for i in old if i not in set(pool)]
 from training.source_motion_categories import observed_motion
 long=[i for i in vocals if observed_motion(rows[i]['observed'])['equal_attacks']>=8]
 assert len(long)==6
 dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)}
 fresh=mod('fresh_verify136','scripts/evaluate-future-attacks-v113.py');fr,rr,fv,ft,fs=fresh.prepare()
 fit=mod('fit_verify136','scripts/fit-source-repeat-subset-v124.py');stats=mod('stats_verify136','scripts/train-vocal-expansion-v128.py').summary
 replays=short=0;verified=[];timings=[]
 assert [(a['seed'],a['variant']) for a in r['results']]==[(seed,encoding) for seed in (17,29) for encoding in ('wide','octave')]
 reg=dict(rows=len(rows),pitched_token_exposures=0,silent_token_exposures=0,exact_pitch_roundtrip=True)
 for row,view in zip(rows,views):
  for token,feature in zip(row['observed'],view):
   if token['pitch'] is None:reg['silent_token_exposures']+=1
   else:
    assert int(torch.round(torch.tensor(feature[8],dtype=torch.float32)*127))==token['pitch'];reg['pitched_token_exposures']+=1
 assert reg==p['register_audit']
 for arm in r['results']:
  seed=arm['seed'];encoding=arm['variant'];control=next(a for a in ref['results'] if a['seed']==seed)
  initial=load_file(str(ROOT/f'training/research-archives/relative-code-v136/initial-seed{seed}.safetensors'))
  original=load_file(str(ROOT/f'training/research-archives/prefix-memory-v131/initial-seed{seed}.safetensors'))
  assert sha(save(original))==control['initial_state_sha256']
  assert all(torch.equal(v,initial[k]) for k,v in original.items()) and torch.count_nonzero(initial['memory_code.weight'])==0
  assert sha(save(initial))==arm['initial_state_sha256']
  common=list(zip(full_batches(old,seed,512,32),full_batches(horn,seed+100000,512,32),full_batches(new,seed+200000,512,32),full_batches(pool,seed+300000,512,16)))
  supp=list(full_batches(vocals,seed+400000,512,16));digest=hashlib.sha256();cdigest=hashlib.sha256();checkpoints={}
  for step in range(513):
   if step in (0,256,512):
    point=next(q for q in arm['curve'] if q['updates']==step);cpcontrol=next(q for q in control['curve'] if q['updates']==step)
    assert point['schedule_sha256']==digest.hexdigest()==cpcontrol['schedule_sha256'] and point['common_schedule_sha256']==cdigest.hexdigest()==cpcontrol['common_schedule_sha256']
    path=ROOT/point['weight_path'];assert sha(path.read_bytes())==point['weight_sha256']
    with safe_open(str(path),framework='pt',device='cpu') as f:assert f.metadata()==dict(architecture='relative-code-v136',encoding=encoding)
    weights=load_file(str(path));model=RelativePitchCodeModel(len(nd),len(nw),encoding);model.load_state_dict(weights);model.eval()
    frozen=[name for name,_ in model.named_parameters() if not name.startswith('memory_')];assert frozen==p['frozen_parameter_names']
    for name in frozen:assert torch.equal(initial[name],weights[name])
    assert sum(q.numel() for q in model.parameters())==arm['parameters']==210880
    assert sum(q.numel() for name,q in model.named_parameters() if name.startswith('memory_'))==arm['trainable_parameters']
    raw=gzip.decompress((ROOT/point['resume_archive']).read_bytes());assert sha(raw)==point['resume_uncompressed_sha256'];cp=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False);checkpoints[step]=cp
    assert cp['seed']==seed and cp['updates']==step and cp['protocol']==p and equal(cp['model'],weights)
    assert all(int(v['step'])==step for v in cp['optimizer']['state'].values())
    if step==0:assert not cp['optimizer']['state'] and equal(weights,initial)
    for ids,key in [(pool,'pool'),(long,'purcell_long')]:assert fit.subset_metrics(model,rows,ids,views,dv,wv)==point[key]
    for ids,key in [(val,'old_validation')]+([(remaining,'old_train_remainder'),(horn,'horn_train'),(new,'complete_train'),(vocals,'purcell')] if step==512 else []):assert evaluate(model,rows,ids,views,dv,wv)==point[key]
    assert evaluate(model,fr,list(range(len(fr))),fv,dv,wv)==point['reserved_source']
    assert stats(point['cases96'])==point['summary96'];slices=[dict(c,events=c['events'][:32],stopped=c['stopped'] if len(c['events'])<32 else None) for c in point['cases96']];assert stats(slices)==point['summary32']
    for k in (0,10,20):
     i=rr[k]['record_index'];out=rollout(model,fr[i],ft[i],fs[i],nd,nw,True,96);assert out['events']==point['cases96'][k]['events'] and out['stopped']==point['cases96'][k]['stopped'];replays+=1
     if step==512:
      out=rollout(model,fr[i],ft[i],fs[i],nd,nw,True,32);assert out['events']==slices[k]['events'] and out['stopped']==slices[k]['stopped'];short+=1
    print('VERIFIED POINT',seed,encoding,step,flush=True)
   if step<512:
    (_,a),(_,b),(_,c),(_,d)=common[step];_,e=supp[step];digest.update(json.dumps(a+b+c+d+e,separators=(',',':')).encode()+b'\n');cdigest.update(json.dumps(a+b+c+d,separators=(',',':')).encode()+b'\n')
  # Reconstruct freeze flags and optimizer membership; replay exact second half.
  model=RelativePitchCodeModel(len(nd),len(nw),encoding);model.load_state_dict(checkpoints[256]['model'])
  for name,q in model.named_parameters():q.requires_grad_(name.startswith('memory_'))
  params=[q for q in model.parameters() if q.requires_grad]
  opt=torch.optim.AdamW(params,lr=.001,weight_decay=.01);opt.load_state_dict(checkpoints[256]['optimizer']);torch.set_rng_state(checkpoints[256]['torch_rng'])
  assert len(opt.state)==len(params)
  for step in range(256,512):
   (_,a),(_,b),(_,c),(_,d)=common[step];_,e=supp[step];model.train();x,n,y,anchors=batch(rows,a+b+c+d+e,views,dv,wv);heads=masked_heads(model,x,n,anchors,'relative');loss=sum((1 if k==0 else .3)*F.cross_entropy(h,y[:,k]) for k,h in enumerate(heads));opt.zero_grad();loss.backward();assert all(q.grad is None for name,q in model.named_parameters() if name in frozen);torch.nn.utils.clip_grad_norm_(params,1);opt.step()
  assert equal(model.state_dict(),checkpoints[512]['model']) and equal(opt.state_dict(),checkpoints[512]['optimizer'])
  assert torch.equal(torch.get_rng_state(),checkpoints[512]['torch_rng'])
  for name in frozen:assert torch.equal(model.state_dict()[name],initial[name])
  verified.append(dict(seed=seed,encoding=encoding,all_frozen_tensors_exact=True,half_optimizer_replay_exact=True,trainable_parameters=arm['trainable_parameters']))
  print('EXACT HALF REPLAY',seed,encoding,256,flush=True)
  model.eval();i=next(i for i in old if len(views[i])==64);x,n,_,_=batch(rows,[i],views,dv,wv);times=[]
  with torch.inference_mode():
   for _ in range(10):model(x,n)
   for _ in range(50):
    started=time.perf_counter();model(x,n);times.append((time.perf_counter()-started)*1000)
  timings.append(dict(seed=seed,encoding=encoding,median_ms=statistics.median(times),p95_ms=sorted(times)[47],context_events=64,parameter_bytes=arm['parameters']*4,weight_file_bytes=(ROOT/arm['curve'][-1]['weight_path']).stat().st_size))
 output=dict(all_checks_passed=True,training_sha256=sha(file.read_bytes()),results=verified,optimizer_updates_replayed=1024,optimizer_updates_new_training=2048,native96_cold_replays=replays,native32_cold_replays=short,timing=dict(machine=platform.machine(),threads=torch.get_num_threads(),torch_version=torch.__version__,results=timings,scope='Warm Linux fixed64event tensor forward incl pitch-code computation; excludes original feature building,IPC,startup,audio,userMac; no full-request500mscertification.'),installed=False,scope='All archived models/counters/freeze flags/schedules checked, all final source metrics and selected cold decoder replays. Exact256->512optimizer replay all four arms/both seeds; first256not replayed. Both new encoding arms fully retained. Original source schedules checked against cached v133, not a cached equal-parameter comparison.')
 (ROOT/'training/reports/relative-code-v136-verification.json').write_text(json.dumps(output,indent=2)+'\n')
if __name__=='__main__':main()
