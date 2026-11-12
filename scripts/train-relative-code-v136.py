#!/usr/bin/env python3
"""Four matched relative-distance encoding trials; no new decoder or corpus."""
import gzip, hashlib, io, json, sys, time
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file, save
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.residual_prefix_memory import ResidualPrefixModel
from training.relative_pitch_code import RelativePitchCodeModel,upgrade
from training.register_written_attack import batch,evaluate,rollout
from training.relative_written_attack import masked_heads
from training.fixed_size_batches import full_batches
import importlib.util

def module(name,path):
 s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 t=module('data136','scripts/train-prefix-memory-v131.py')
 rows,old,horn,val,new,views,_,_,_,ds,ws,nd,nw,hashes,vocals=t.setup()
 refpath=ROOT/'training/reports/frozen-prefix-v133-training.json';ref=json.loads(refpath.read_text());assert ref['complete'] and hashes==ref['protocol']['source_hashes']
 base_ref=json.loads((ROOT/'training/reports/prefix-memory-v131-training.json').read_text());pool=base_ref['protocol']['pool_indices'];remainder=[i for i in old if i not in set(pool)]
 from training.source_motion_categories import observed_motion
 long=[i for i in vocals if observed_motion(rows[i]['observed'])['equal_attacks']>=8]
 dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)}
 fresh=module('fresh136','scripts/evaluate-future-attacks-v113.py');fr,rr,fv,ft,fs=fresh.prepare()
 stats=module('stats136','scripts/train-vocal-expansion-v128.py').summary
 fit=module('fit136','scripts/fit-source-repeat-subset-v124.py')
 archive=ROOT/'training/research-archives/relative-code-v136';archive.mkdir(exist_ok=False)
 prototype=RelativePitchCodeModel(len(nd),len(nw),'wide')
 assert sum(q.numel() for q in prototype.parameters())==210880 and sum(q.numel() for q in prototype.parameters())*4<2*1024*1024
 frozen_names=[k for k,_ in prototype.named_parameters() if not k.startswith('memory_')]
 # Verify the register coordinate retains actual pitch before any training.
 register_audit=dict(rows=len(rows),pitched_token_exposures=0,silent_token_exposures=0,exact_pitch_roundtrip=True)
 for row,view in zip(rows,views):
  assert len(row['observed'])==len(view)
  for token,feature in zip(row['observed'],view):
   if token['pitch'] is None:register_audit['silent_token_exposures']+=1
   else:
    recovered=int(torch.round(torch.tensor(feature[8],dtype=torch.float32)*127))
    assert recovered==token['pitch'];register_audit['pitched_token_exposures']+=1
 protocol=dict(experiment='v136 observed per-event relative pitch coordinate geometry',
 seeds=[17,29],variants=['wide','octave'],updates=512,checkpoints=[0,256,512],batch_size=128,
 reference_path=str(refpath.relative_to(ROOT)),reference_sha256=sha(refpath.read_bytes()),
 reference_scope='Cached v133initial metrics and same schedule only; main comparison is four NEW equal-parameter wide/octave runs, not a cached no-feature control.',
 frozen_parameter_names=frozen_names,source_hashes=hashes,durations=nd,waits=nw,register_audit=register_audit,
 architecture='Original prefix model plus zero-initialized2->96bias-free memory_code projection,192extra parameters;210880total/180960trainable, same in both variants. Original29920parameters frozen.',
 input='Reconstruct actual observed MIDI integer from register scalar, subtract last observed attack for every prefix event. Wide:sin/cos of difference mod256; octave:sin/cos mod12. Rest/skip/multirest/padding code zero. Same2channels and norms, period/connectivity geometry is the intervention; not equal information capacity of auxiliary code. Original adjacent/register/clock/role channels remain.',
 causality='Whole observed prefix only, <=64events; all prior events anchored to its last OBSERVED attack, no source target/future/key. Recompute on edits; not a streaming cache contract.',
 initialization='Both v131common initial states upgraded with exactly zero192new weights. All original tensors copied; both encoding tensors identical per seed. All23774source-row logits and3raw96prefix checks per model must equal the original initial model before optimization.',
 optimizer='Fresh AdamW lr.001 decay.01 clip1 on memory_ parameters only; same original pitch CE+.3other heads. No v135contour replay, ranking loss or decoder intervention.',
 source_schedule='Exactly v13332old+32horn+32complete+16old141repeat-tail+16Purcell, same full shuffled streams/carried tails/seeds,65536exposures per model. All cached full/common hashes checked.',
 evaluation='All seeds/fixed0,256,512source fit/retention, real Purcell exits/repeats, old/reused validation, all30raw32/96prefixes and same24/cycles/directional24/bounds/coverage. No best seed/checkpoint; BoismortierOp40unused.',
 prior_art='v104numeric register remains, data roundtrip shows no loss of raw pitch. v122source-rhythm scaffold did not solve older-model loops. v67duration-weighted relative-chroma profile harmed retrieval pair matching; this is ordered per-event geometry in direct one-note prediction, not proof chroma universally works. v118transposition augmentation failed; no augmentation repeated here.',
 hardware='Pretraining total-parameter storage cap2MiB, bounded64events; warm Linux-only tensor timing planned, not Mac/full request500mscertification.',
 production='Research only, no Studio/backend/installer or source rewrite. No key assumption, allowed-scale filter, repetition cap, forced turn, output reweighting/reranking/retrieval/resampling or background scheduler.',installed=False)
 protocol_path=ROOT/'training/reports/relative-code-v136-protocol.json'
 assert not protocol_path.exists();protocol_path.write_text(json.dumps(protocol,indent=2)+'\n')
 results=[];started=time.time()
 for seed in protocol['seeds']:
  control=next(a for a in ref['results'] if a['seed']==seed)
  original=load_file(str(ROOT/f'training/research-archives/prefix-memory-v131/initial-seed{seed}.safetensors'))
  assert sha(save(original))==control['initial_state_sha256']
  initial=upgrade(original,len(nd),len(nw),'wide').state_dict()
  save_file(initial,str(archive/f'initial-seed{seed}.safetensors'))
  for encoding in protocol['variants']:
   model=RelativePitchCodeModel(len(nd),len(nw),encoding);model.load_state_dict(initial)
   assert sha(save(model.state_dict()))==sha(save(initial))
   for name,param in model.named_parameters():param.requires_grad_(name.startswith('memory_'))
   learned=[p for p in model.parameters() if p.requires_grad];assert len(learned)>0
   check=ResidualPrefixModel(len(nd),len(nw),'history');check.load_state_dict(original);check.eval();model.eval()
   with torch.no_grad():
    for at in range(0,len(rows),128):
     x,n,_,_=batch(rows,list(range(at,min(at+128,len(rows)))),views,dv,wv)
     for a,b in zip(model(x,n),check(x,n)):assert torch.equal(a,b)
   with torch.no_grad():
    for k in (0,10,20):
     i=rr[k]['record_index'];out=rollout(model,fr[i],ft[i],fs[i],nd,nw,True,96);expected=control['curve'][0]['cases96'][k];assert out['events']==expected['events'] and out['stopped']==expected['stopped']
   del check
   print('INITIAL VERIFIED',seed,encoding,len(rows),'trainable',sum(p.numel() for p in learned),flush=True)
   opt=torch.optim.AdamW(learned,lr=.001,weight_decay=.01)
   common=list(zip(full_batches(old,seed,512,32),full_batches(horn,seed+100000,512,32),full_batches(new,seed+200000,512,32),full_batches(pool,seed+300000,512,16)))
   supp=list(full_batches(vocals,seed+400000,512,16));digest=hashlib.sha256();cdigest=hashlib.sha256();curve=[];logs=[]
   for step in range(513):
    if step in protocol['checkpoints']:
     model.eval();expected=next(p for p in control['curve'] if p['updates']==step)
     assert digest.hexdigest()==expected['schedule_sha256'] and cdigest.hexdigest()==expected['common_schedule_sha256']
     for name in frozen_names:assert torch.equal(model.state_dict()[name],initial[name])
     path=ROOT/f'training/weights/research/relative-code-v136-{encoding}-seed{seed}-step{step}.safetensors'
     save_file(model.state_dict(),str(path),metadata=dict(architecture='relative-code-v136',encoding=encoding))
     buf=io.BytesIO();torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),seed=seed,encoding=encoding,updates=step,protocol=protocol),buf)
     resume=archive/f'{encoding}-seed{seed}-step{step}-resume.pt.gz';resume.write_bytes(gzip.compress(buf.getvalue(),mtime=0))
     if step==0:
      keys=['pool','purcell_long','purcell','old_train_remainder','horn_train','complete_train','old_validation','reserved_source','cases96','summary96','summary32'];metrics={k:expected[k] for k in keys}
     else:
      cases=[dict(roster_index=k,**rollout(model,fr[a['record_index']],ft[a['record_index']],fs[a['record_index']],nd,nw,True,96)) for k,a in enumerate(rr)]
      short=[dict(c,events=c['events'][:32],stopped=c['stopped'] if len(c['events'])<32 else None) for c in cases]
      metrics=dict(pool=fit.subset_metrics(model,rows,pool,views,dv,wv),purcell_long=fit.subset_metrics(model,rows,long,views,dv,wv),purcell=evaluate(model,rows,vocals,views,dv,wv),old_train_remainder=evaluate(model,rows,remainder,views,dv,wv),horn_train=evaluate(model,rows,horn,views,dv,wv),complete_train=evaluate(model,rows,new,views,dv,wv),old_validation=evaluate(model,rows,val,views,dv,wv),reserved_source=evaluate(model,fr,list(range(len(fr))),fv,dv,wv),cases96=cases,summary96=stats(cases),summary32=stats(short))
     curve.append(dict(updates=step,**metrics,weight_path=str(path.relative_to(ROOT)),weight_sha256=sha(path.read_bytes()),resume_archive=str(resume.relative_to(ROOT)),resume_uncompressed_sha256=sha(buf.getvalue()),schedule_sha256=digest.hexdigest(),common_schedule_sha256=cdigest.hexdigest()))
     print('POINT',seed,encoding,step,metrics['purcell_long']['confusion'],metrics['summary96'],flush=True)
    if step==512:break
    (_,a),(_,b),(_,c),(_,d)=common[step];_,e=supp[step];ids=a+b+c+d+e
    digest.update(json.dumps(ids,separators=(',',':')).encode()+b'\n');cdigest.update(json.dumps(a+b+c+d,separators=(',',':')).encode()+b'\n')
    model.train();x,n,y,anchors=batch(rows,ids,views,dv,wv);heads=masked_heads(model,x,n,anchors,'relative')
    loss=sum((1 if k==0 else .3)*F.cross_entropy(h,y[:,k]) for k,h in enumerate(heads));assert torch.isfinite(loss)
    opt.zero_grad();loss.backward();assert all(p.grad is None for name,p in model.named_parameters() if name in frozen_names)
    torch.nn.utils.clip_grad_norm_(learned,1);opt.step()
    if (step+1)%128==0:logs.append(dict(updates=step+1,loss=float(loss.detach())));print('UPDATE',seed,encoding,logs[-1],flush=True)
   results.append(dict(seed=seed,variant=encoding,parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in learned),initial_state_sha256=sha(save(initial)),initial_source_logits_checked=len(rows),initial_native96_checks=3,curve=curve,loss_logs=logs))
   (ROOT/'training/reports/relative-code-v136-training.json').write_text(json.dumps(dict(protocol=protocol,results=results,complete=len(results)==4,optimizer_updates=512*len(results),seconds=time.time()-started,music_quality_verified=False,installed=False,decision='RESEARCH_ONLY_NO_PROMOTION'),indent=2)+'\n')
if __name__=='__main__':main()
