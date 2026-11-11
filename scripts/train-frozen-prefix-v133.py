#!/usr/bin/env python3
"""Freeze original core vs cached v131 joint training; exact source stream and init."""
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
 t=module('data133','scripts/train-prefix-memory-v131.py')
 rows,old,horn,val,new,views,_,_,_,ds,ws,nd,nw,hashes,vocals=t.setup()
 refpath=ROOT/'training/reports/prefix-memory-v131-training.json';ref=json.loads(refpath.read_text());assert ref['complete'] and hashes==ref['protocol']['source_hashes']
 pool=ref['protocol']['pool_indices'];remainder=[i for i in old if i not in set(pool)]
 from training.source_motion_categories import observed_motion
 long=[i for i in vocals if observed_motion(rows[i]['observed'])['equal_attacks']>=8]
 dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)}
 fresh=module('fresh133','scripts/evaluate-future-attacks-v113.py');fr,rr,fv,ft,fs=fresh.prepare()
 stats=module('stats133','scripts/train-vocal-expansion-v128.py').summary
 fit=module('fit133','scripts/fit-source-repeat-subset-v124.py')
 archive=ROOT/'training/research-archives/frozen-prefix-v133';archive.mkdir(exist_ok=False)
 prototype=ResidualPrefixModel(len(nd),len(nw),'history')
 frozen_names=[k for k,_ in prototype.named_parameters() if not k.startswith('memory_')]
 protocol=dict(experiment='v133 freeze original core versus cached v131 jointly trained history model',
 seeds=[17,29],updates=512,checkpoints=[0,256,512],batch_size=128,
 reference_path=str(refpath.relative_to(ROOT)),reference_sha256=sha(refpath.read_bytes()),
 cached_control='Both v131 history runs, same original v106 parents, identical common initialization and all65536source exposures. Not four new runs.',
 frozen_parameter_names=frozen_names,source_hashes=hashes,durations=nd,waits=nw,
 change='Freeze all original parameters including shared pitch/role embeddings, GRU and original four heads. Train only memory_ parameters. Architecture and raw inference unchanged; total capacity same but trainable capacity and optimizer parameter sets intentionally differ.',
 initialization='Exact archived v131 history/token common initial tensors per seed; zero branch output heads; all23774source logits checked against cached initial model.',
 optimizer='Fresh AdamW lr.001 decay.01 clip1 on memory_ parameters only. Original pitch CE+.3other head CE; no ranking or generated-state target.',
 source_schedule='Exactly cached v131:32old+32horn+32complete+16old141repeat-tail+16Purcell, full shuffled traversals/carried tails, seeds seed/+100000/+200000/+300000/+400000. No source/label change.',
 evaluation='Fixed0/256/512 all seeds; source fit and normal retention; all30 reused raw96 prefixes plus32slice. Same24/cycles/directional24/bounds/stops/coverage together; no seed/checkpoint selection. BoismortierOp40 untouched. Not musicality or generalization certification.',
 prior_art='v15 frozen-base parallel-GRU personal-distillation residual had no validated benefit; differs in base/source/task/branch. Freezing is not a new universal idea. This tests v132 coadaptation hypothesis in v131 controlled setting, not proof of cause.',
 hardware='Same210688parameter architecture and bounded64events; v131 Linux warm timing only. No new full-request or Mac certification.',
 production='No Studio/backend route/installer change; no output reranking, forced turn, cap, resampling, source lookup or background scheduler.',installed=False)
 protocol_path=ROOT/'training/reports/frozen-prefix-v133-protocol.json'
 assert not protocol_path.exists();protocol_path.write_text(json.dumps(protocol,indent=2)+'\n')
 results=[];started=time.time()
 for seed in protocol['seeds']:
  control=next(a for a in ref['results'] if a['seed']==seed and a['variant']=='history')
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
  supp=list(full_batches(vocals,seed+400000,512,16));digest=hashlib.sha256();cdigest=hashlib.sha256();curve=[];logs=[]
  for step in range(513):
   if step in protocol['checkpoints']:
    model.eval();expected=next(p for p in control['curve'] if p['updates']==step)
    assert digest.hexdigest()==expected['schedule_sha256'] and cdigest.hexdigest()==expected['common_schedule_sha256']
    for name in frozen_names:assert torch.equal(model.state_dict()[name],initial[name])
    path=ROOT/f'training/weights/research/frozen-prefix-v133-seed{seed}-step{step}.safetensors'
    save_file(model.state_dict(),str(path),metadata=dict(architecture='prefix-memory-v131',mode='history',training='frozen-core-v133'))
    buf=io.BytesIO();torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),seed=seed,updates=step,protocol=protocol),buf)
    resume=archive/f'seed{seed}-step{step}-resume.pt.gz';resume.write_bytes(gzip.compress(buf.getvalue(),mtime=0))
    if step==0:
     keys=['pool','purcell_long','purcell','old_train_remainder','horn_train','complete_train','old_validation','reserved_source','cases96','summary96','summary32'];metrics={k:expected[k] for k in keys}
    else:
     cases=[dict(roster_index=k,**rollout(model,fr[a['record_index']],ft[a['record_index']],fs[a['record_index']],nd,nw,True,96)) for k,a in enumerate(rr)]
     short=[dict(c,events=c['events'][:32],stopped=c['stopped'] if len(c['events'])<32 else None) for c in cases]
     metrics=dict(pool=fit.subset_metrics(model,rows,pool,views,dv,wv),purcell_long=fit.subset_metrics(model,rows,long,views,dv,wv),purcell=evaluate(model,rows,vocals,views,dv,wv),old_train_remainder=evaluate(model,rows,remainder,views,dv,wv),horn_train=evaluate(model,rows,horn,views,dv,wv),complete_train=evaluate(model,rows,new,views,dv,wv),old_validation=evaluate(model,rows,val,views,dv,wv),reserved_source=evaluate(model,fr,list(range(len(fr))),fv,dv,wv),cases96=cases,summary96=stats(cases),summary32=stats(short))
    curve.append(dict(updates=step,**metrics,weight_path=str(path.relative_to(ROOT)),weight_sha256=sha(path.read_bytes()),resume_archive=str(resume.relative_to(ROOT)),resume_uncompressed_sha256=sha(buf.getvalue()),schedule_sha256=digest.hexdigest(),common_schedule_sha256=cdigest.hexdigest()))
    print('POINT',seed,step,metrics['purcell_long']['confusion'],metrics['summary96'],flush=True)
   if step==512:break
   (_,a),(_,b),(_,c),(_,d)=common[step];_,e=supp[step];ids=a+b+c+d+e
   digest.update(json.dumps(ids,separators=(',',':')).encode()+b'\n');cdigest.update(json.dumps(a+b+c+d,separators=(',',':')).encode()+b'\n')
   model.train();x,n,y,anchors=batch(rows,ids,views,dv,wv);heads=masked_heads(model,x,n,anchors,'relative')
   loss=sum((1 if k==0 else .3)*F.cross_entropy(h,y[:,k]) for k,h in enumerate(heads));assert torch.isfinite(loss)
   opt.zero_grad();loss.backward();assert all(p.grad is None for name,p in model.named_parameters() if name in frozen_names)
   torch.nn.utils.clip_grad_norm_(learned,1);opt.step()
   if (step+1)%128==0:logs.append(dict(updates=step+1,loss=float(loss.detach())));print('UPDATE',seed,logs[-1],flush=True)
  results.append(dict(seed=seed,variant='frozen_core',parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in learned),initial_state_sha256=sha(save(initial)),initial_source_logits_checked=len(rows),curve=curve,loss_logs=logs))
  (ROOT/'training/reports/frozen-prefix-v133-training.json').write_text(json.dumps(dict(protocol=protocol,results=results,complete=len(results)==2,optimizer_updates=512*len(results),seconds=time.time()-started,music_quality_verified=False,installed=False,decision='RESEARCH_ONLY_NO_PROMOTION'),indent=2)+'\n')
if __name__=='__main__':main()
