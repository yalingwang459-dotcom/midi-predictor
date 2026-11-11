#!/usr/bin/env python3
"""Matched true-source contour replay with all original cohort doses retained."""
import gzip, hashlib, io, json, sys, time
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file, save
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.residual_prefix_memory import ResidualPrefixModel
from training.register_written_attack import batch,evaluate,rollout
from training.relative_written_attack import masked_heads
from training.fixed_size_batches import full_batches
import importlib.util

def module(name,path):
 s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 t=module('data135','scripts/train-prefix-memory-v131.py')
 rows,old,horn,val,new,views,_,_,_,ds,ws,nd,nw,hashes,vocals=t.setup()
 refpath=ROOT/'training/reports/frozen-prefix-v133-training.json';ref=json.loads(refpath.read_text());assert ref['complete'] and hashes==ref['protocol']['source_hashes']
 base_ref=json.loads((ROOT/'training/reports/prefix-memory-v131-training.json').read_text());pool=base_ref['protocol']['pool_indices'];remainder=[i for i in old if i not in set(pool)]
 from training.source_motion_categories import observed_motion
 long=[i for i in vocals if observed_motion(rows[i]['observed'])['equal_attacks']>=8]
 contours={name:[i for i in ids if observed_motion(rows[i]['observed'])['step_intervals']>=8] for name,ids in [('old',old),('horn',horn),('complete',new)]}
 assert [len(contours[k]) for k in ('old','horn','complete')]==[13,232,17]
 dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)}
 fresh=module('fresh135','scripts/evaluate-future-attacks-v113.py');fr,rr,fv,ft,fs=fresh.prepare()
 stats=module('stats135','scripts/train-vocal-expansion-v128.py').summary
 fit=module('fit135','scripts/fit-source-repeat-subset-v124.py')
 archive=ROOT/'training/research-archives/contour-replay-v135';archive.mkdir(exist_ok=False)
 prototype=ResidualPrefixModel(len(nd),len(nw),'history')
 frozen_names=[k for k,_ in prototype.named_parameters() if not k.startswith('memory_')]
 protocol=dict(experiment='v135 same-cohort true-source long-contour replay vs cached v133 frozen-core control',
 seeds=[17,29],updates=512,checkpoints=[0,256,512],batch_size=128,
 reference_path=str(refpath.relative_to(ROOT)),reference_sha256=sha(refpath.read_bytes()),
 cached_control='Both v133 frozen-core runs. Two new512update arms, not four new runs. Same original v131initial states and original v106parents; no rejected final used as parent.',
 frozen_parameter_names=frozen_names,source_hashes=hashes,durations=nd,waits=nw,contour_indices=contours,prior_audit_sha256=sha((ROOT/'training/reports/frozen-residuals-v134.json').read_bytes()),
 change='Only source schedule changes. In each original32old/horn/complete minibatch, keep first24 and replace last8 with full shuffled traversals of SAMEcohort actual observed step_intervals>=8positions. Original16old-repeat-tail and16Purcell streams unchanged. Identical total128and original cohort doses.',
 selection='Historical v123 TRAIN-only8observed step intervals criterion, not generated test pitch/direction or target category. All262eligible positions admitted: real repeats, continuations, reversals and larger intervals remain. No exit quota or label change. Oversampling not asserted optimal.',
 initialization='Exact archived v131common initial tensors, zero branch heads. Both seeds/all23774source-row initial logits checked. Freeze original29920parameters, learn180768memory parameters; same210688total as cached frozen-core control.',
 optimizer='Same fresh AdamW lr.001 decay.01 clip1 memory_ only; pitch CE+.3other head CE. No output rule, ranking loss or generated-state target.',
 source_schedule='Original32streams use exactv133source seeds; supplementary contour8streams old/horn/complete seeds seed+500000/+600000/+700000; full shuffled passes/carried tails. Keep first24percohort+both16streams:104common exposures/update; replace24/128=18.75percent. Cohort counts unchanged; per-work and per-position exposure deliberately changes.',
 evaluation='Both seeds/all0,256,512points, exact original cohorts/source-fit retention, all natural262contour targets including opposite/continuing/other categories, six Purcell witnesses, old validation and reused30prefix raw32/96. All same24/cycles/directional24/bounds/coverage; no bestseed/milestone. BoismortierOp40unused.',
 prior_art='v125repeat replay improved some raw loops; v128Purcell replay alone failed exits; v131/v133history branches fit those exits but drift remains. v134source-fed audit finds long8source reversals recognized14/82and9/82under frozen models. Replaying observed-motion contexts is supervised learning, not new source collection or proof of musicality.',
 hardware='Architecture/inference unchanged,210688parameters; no new user-Mac or500msrequest certification.',
 production='Studio/backend route/installer unchanged. No cap, forced turn, output switching/reranking/retrieval, resampling, generated pseudo-label or background scheduler.',installed=False)
 protocol_path=ROOT/'training/reports/contour-replay-v135-protocol.json'
 assert not protocol_path.exists();protocol_path.write_text(json.dumps(protocol,indent=2)+'\n')
 results=[];started=time.time()
 for seed in protocol['seeds']:
  control=next(a for a in ref['results'] if a['seed']==seed)
  initial=load_file(str(ROOT/f'training/research-archives/prefix-memory-v131/initial-seed{seed}.safetensors'))
  assert sha(save(initial))==control['initial_state_sha256']
  model=ResidualPrefixModel(len(nd),len(nw),'history');model.load_state_dict(initial)
  for name,param in model.named_parameters():param.requires_grad_(name.startswith('memory_'))
  learned=[p for p in model.parameters() if p.requires_grad];assert len(learned)>0
  check=ResidualPrefixModel(len(nd),len(nw),'history');check.load_state_dict(initial);check.eval();model.eval()
  with torch.no_grad():
   for at in range(0,len(rows),128):
    x,n,_,_=batch(rows,list(range(at,min(at+128,len(rows)))),views,dv,wv)
    for a,b in zip(model(x,n),check(x,n)):assert torch.equal(a,b)
  del check
  print('INITIAL VERIFIED',seed,len(rows),'trainable',sum(p.numel() for p in learned),flush=True)
  opt=torch.optim.AdamW(learned,lr=.001,weight_decay=.01)
  common=list(zip(full_batches(old,seed,512,32),full_batches(horn,seed+100000,512,32),full_batches(new,seed+200000,512,32),full_batches(pool,seed+300000,512,16)))
  supp=list(full_batches(vocals,seed+400000,512,16));targeted={name:list(full_batches(contours[name],seed+offset,512,8)) for name,offset in [('old',500000),('horn',600000),('complete',700000)]};digest=hashlib.sha256();cdigest=hashlib.sha256();control_digest=hashlib.sha256();curve=[];logs=[]
  for step in range(513):
   if step in protocol['checkpoints']:
    model.eval();expected=next(p for p in control['curve'] if p['updates']==step)
    assert control_digest.hexdigest()==expected['schedule_sha256']
    for name in frozen_names:assert torch.equal(model.state_dict()[name],initial[name])
    path=ROOT/f'training/weights/research/contour-replay-v135-seed{seed}-step{step}.safetensors'
    save_file(model.state_dict(),str(path),metadata=dict(architecture='prefix-memory-v131',mode='history',training='contour-replay-v135'))
    buf=io.BytesIO();torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),seed=seed,updates=step,protocol=protocol),buf)
    resume=archive/f'seed{seed}-step{step}-resume.pt.gz';resume.write_bytes(gzip.compress(buf.getvalue(),mtime=0))
    if step==0:
     keys=['pool','purcell_long','purcell','old_train_remainder','horn_train','complete_train','old_validation','reserved_source','cases96','summary96','summary32'];metrics={k:expected[k] for k in keys}
    else:
     cases=[dict(roster_index=k,**rollout(model,fr[a['record_index']],ft[a['record_index']],fs[a['record_index']],nd,nw,True,96)) for k,a in enumerate(rr)]
     short=[dict(c,events=c['events'][:32],stopped=c['stopped'] if len(c['events'])<32 else None) for c in cases]
     metrics=dict(pool=fit.subset_metrics(model,rows,pool,views,dv,wv),purcell_long=fit.subset_metrics(model,rows,long,views,dv,wv),purcell=evaluate(model,rows,vocals,views,dv,wv),old_train_remainder=evaluate(model,rows,remainder,views,dv,wv),horn_train=evaluate(model,rows,horn,views,dv,wv),complete_train=evaluate(model,rows,new,views,dv,wv),old_validation=evaluate(model,rows,val,views,dv,wv),reserved_source=evaluate(model,fr,list(range(len(fr))),fv,dv,wv),cases96=cases,summary96=stats(cases),summary32=stats(short))
    metrics=dict(metrics,contours=fit.subset_metrics(model,rows,contours['old']+contours['horn']+contours['complete'],views,dv,wv))
    curve.append(dict(updates=step,**metrics,weight_path=str(path.relative_to(ROOT)),weight_sha256=sha(path.read_bytes()),resume_archive=str(resume.relative_to(ROOT)),resume_uncompressed_sha256=sha(buf.getvalue()),schedule_sha256=digest.hexdigest(),common_schedule_sha256=cdigest.hexdigest(),control_schedule_sha256=control_digest.hexdigest()))
    print('POINT',seed,step,metrics['purcell_long']['confusion'],metrics['summary96'],flush=True)
   if step==512:break
   (_,a),(_,b),(_,c),(_,d)=common[step];_,e=supp[step];ta=targeted['old'][step][1];tb=targeted['horn'][step][1];tc=targeted['complete'][step][1]
   ids=a[:24]+ta+b[:24]+tb+c[:24]+tc+d+e
   control_digest.update(json.dumps(a+b+c+d+e,separators=(',',':')).encode()+b'\n')
   digest.update(json.dumps(ids,separators=(',',':')).encode()+b'\n');cdigest.update(json.dumps(a[:24]+b[:24]+c[:24]+d+e,separators=(',',':')).encode()+b'\n')
   model.train();x,n,y,anchors=batch(rows,ids,views,dv,wv);heads=masked_heads(model,x,n,anchors,'relative')
   loss=sum((1 if k==0 else .3)*F.cross_entropy(h,y[:,k]) for k,h in enumerate(heads));assert torch.isfinite(loss)
   opt.zero_grad();loss.backward();assert all(p.grad is None for name,p in model.named_parameters() if name in frozen_names)
   torch.nn.utils.clip_grad_norm_(learned,1);opt.step()
   if (step+1)%128==0:logs.append(dict(updates=step+1,loss=float(loss.detach())));print('UPDATE',seed,logs[-1],flush=True)
  results.append(dict(seed=seed,variant='contour_replay',parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in learned),initial_state_sha256=sha(save(initial)),initial_source_logits_checked=len(rows),curve=curve,loss_logs=logs))
  (ROOT/'training/reports/contour-replay-v135-training.json').write_text(json.dumps(dict(protocol=protocol,results=results,complete=len(results)==2,optimizer_updates=512*len(results),seconds=time.time()-started,music_quality_verified=False,installed=False,decision='RESEARCH_ONLY_NO_PROMOTION'),indent=2)+'\n')
if __name__=='__main__':main()
