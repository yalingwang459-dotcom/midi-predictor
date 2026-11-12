#!/usr/bin/env python3
"""Independently reconstruct work-uniform source stream and replay both optimization halves."""
import gzip, hashlib, importlib.util, io, json, sys, random
from collections import Counter,deque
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

def independent_work_batches(rows,indices,seed,updates,size):
 # Independent draw-by-draw implementation; do not call work_balanced_batches.
 groups={}
 for i in indices:groups.setdefault(rows[i]['canonical_work'],[]).append(i)
 work_rng=random.Random(seed);work_queue=deque();row_queues={w:deque() for w in groups}
 row_rng={w:random.Random(int.from_bytes(hashlib.sha256(f'{seed}:{w}'.encode()).digest()[:8],'little')) for w in groups}
 batches=[]
 for _ in range(updates):
  batch=[]
  for _ in range(size):
   if not work_queue:
    order=sorted(groups);work_rng.shuffle(order);work_queue.extend(order)
   work=work_queue.popleft()
   if not row_queues[work]:
    order=list(groups[work]);row_rng[work].shuffle(order);row_queues[work].extend(order)
   batch.append(row_queues[work].popleft())
  batches.append(batch)
 return batches

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 file=ROOT/'training/reports/work-balance-v138-training.json';r=json.loads(file.read_text());assert r['complete'] and r['optimizer_updates']==1024;p=r['protocol']
 assert p==json.loads((ROOT/'training/reports/work-balance-v138-protocol.json').read_text())
 refpath=ROOT/p['reference_path'];assert sha(refpath.read_bytes())==p['reference_sha256'];ref=json.loads(refpath.read_text())
 data=mod('data_verify138','scripts/train-prefix-memory-v131.py')
 rows,old,horn,val,new,views,_,_,_,ds,ws,nd,nw,hashes,vocals=data.setup();assert hashes==p['source_hashes'] and nd==p['durations'] and nw==p['waits']
 base_ref=json.loads((ROOT/'training/reports/prefix-memory-v131-training.json').read_text());pool=base_ref['protocol']['pool_indices'];remaining=[i for i in old if i not in set(pool)]
 from training.source_motion_categories import observed_motion
 long=[i for i in vocals if observed_motion(rows[i]['observed'])['equal_attacks']>=8]
 assert len(long)==6
 auditpath=ROOT/p['exposure_audit_path'];assert sha(auditpath.read_bytes())==p['exposure_audit_sha256'];audit=json.loads(auditpath.read_text());assert hashes==audit['source_hashes']
 assert [(a['seed'],a['variant']) for a in r['results']]==[(17,'work_balanced'),(29,'work_balanced')]
 dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)}
 fresh=mod('fresh_verify138','scripts/evaluate-future-attacks-v113.py');fr,rr,fv,ft,fs=fresh.prepare()
 fit=mod('fit_verify138','scripts/fit-source-repeat-subset-v124.py');stats=mod('stats_verify138','scripts/train-vocal-expansion-v128.py').summary
 replays=short=0;verified=[]
 for arm in r['results']:
  seed=arm['seed'];control=next(a for a in ref['results'] if a['seed']==seed and a['variant']=='wide')
  initial=load_file(str(ROOT/f'training/research-archives/relative-code-v136/initial-seed{seed}.safetensors'))
  assert sha(save(initial))==arm['initial_state_sha256']==control['initial_state_sha256']
  common=list(zip(full_batches(old,seed,512,32),full_batches(horn,seed+100000,512,32),full_batches(new,seed+200000,512,32),full_batches(pool,seed+300000,512,16)))
  supp=list(full_batches(vocals,seed+400000,512,16));balanced=independent_work_batches(rows,new,seed+200000,512,32);digest=hashlib.sha256();cdigest=hashlib.sha256();control_digest=hashlib.sha256();checkpoints={};planned=next(a for a in audit['results'] if a['seed']==seed)['schedule_hashes']
  counts=Counter(rows[i]['canonical_work'] for ids in balanced for i in ids);assert len(counts)==4 and set(counts.values())=={4096}
  for step in range(513):
   if step in (0,256,512):
    point=next(q for q in arm['curve'] if q['updates']==step);cpcontrol=next(q for q in control['curve'] if q['updates']==step)
    assert point['schedule_sha256']==digest.hexdigest() and point['common_schedule_sha256']==cdigest.hexdigest()
    assert point['control_schedule_sha256']==control_digest.hexdigest()==cpcontrol['schedule_sha256']
    if step:assert digest.hexdigest()==planned[str(step)]['balanced_schedule_sha256'] and cdigest.hexdigest()==planned[str(step)]['shared96_sha256']
    path=ROOT/point['weight_path'];assert sha(path.read_bytes())==point['weight_sha256']
    with safe_open(str(path),framework='pt',device='cpu') as f:assert f.metadata()==dict(architecture='relative-code-v136',encoding='wide',training='work-balance-v138')
    weights=load_file(str(path));model=RelativePitchCodeModel(len(nd),len(nw),'wide');model.load_state_dict(weights);model.eval()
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
    print('VERIFIED POINT',seed,step,flush=True)
   if step<512:
    (_,a),(_,b),(_,c),(_,d)=common[step];_,e=supp[step];replacement=balanced[step];assert len(replacement)==32 and set(replacement)<=set(new)
    digest.update(json.dumps(a+b+replacement+d+e,separators=(',',':')).encode()+b'\n');cdigest.update(json.dumps(a+b+d+e,separators=(',',':')).encode()+b'\n');control_digest.update(json.dumps(a+b+c+d+e,separators=(',',':')).encode()+b'\n')
  # Reconstruct freeze flags and optimizer membership; replay exact second half.
  model=RelativePitchCodeModel(len(nd),len(nw),'wide');model.load_state_dict(checkpoints[256]['model'])
  for name,q in model.named_parameters():q.requires_grad_(name.startswith('memory_'))
  params=[q for q in model.parameters() if q.requires_grad]
  opt=torch.optim.AdamW(params,lr=.001,weight_decay=.01);opt.load_state_dict(checkpoints[256]['optimizer']);torch.set_rng_state(checkpoints[256]['torch_rng'])
  assert len(opt.state)==len(params)
  for step in range(256,512):
   (_,a),(_,b),(_,c),(_,d)=common[step];_,e=supp[step];model.train();x,n,y,anchors=batch(rows,a+b+balanced[step]+d+e,views,dv,wv);heads=masked_heads(model,x,n,anchors,'relative');loss=sum((1 if k==0 else .3)*F.cross_entropy(h,y[:,k]) for k,h in enumerate(heads));opt.zero_grad();loss.backward();assert all(q.grad is None for name,q in model.named_parameters() if name in frozen);torch.nn.utils.clip_grad_norm_(params,1);opt.step()
  assert equal(model.state_dict(),checkpoints[512]['model']) and equal(opt.state_dict(),checkpoints[512]['optimizer'])
  assert torch.equal(torch.get_rng_state(),checkpoints[512]['torch_rng'])
  for name in frozen:assert torch.equal(model.state_dict()[name],initial[name])
  verified.append(dict(seed=seed,all_frozen_tensors_exact=True,half_optimizer_replay_exact=True,trainable_parameters=arm['trainable_parameters']))
  print('EXACT HALF REPLAY',seed,256,flush=True)
 output=dict(all_checks_passed=True,training_sha256=sha(file.read_bytes()),results=verified,optimizer_updates_replayed=512,optimizer_updates_new_training=1024,native96_cold_replays=replays,native32_cold_replays=short,installed=False,scope='All archived models/counters/freeze flags/schedules checked, all final source metrics and selected cold decoder replays. Exact256->512optimizer replay both seeds; first256not replayed. Cached v136wide controls unchanged. Source work slots and per-work rows reconstructed via independent deque/RNGimplementation, all96common slots and cohort counts preserved.')
 (ROOT/'training/reports/work-balance-v138-verification.json').write_text(json.dumps(output,indent=2)+'\n')
if __name__=='__main__':main()
