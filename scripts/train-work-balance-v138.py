#!/usr/bin/env python3
"""Work-uniform complete cohort vs cached position-uniform source stream."""
import gzip, hashlib, io, json, sys, time
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file, save
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.relative_pitch_code import RelativePitchCodeModel
from training.register_written_attack import batch,evaluate,rollout
from training.relative_written_attack import masked_heads
from training.fixed_size_batches import full_batches
from training.work_balanced_batches import work_balanced_batches
import importlib.util

def module(name,path):
 s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 t=module('data138','scripts/train-prefix-memory-v131.py')
 rows,old,horn,val,new,views,_,_,_,ds,ws,nd,nw,hashes,vocals=t.setup()
 refpath=ROOT/'training/reports/relative-code-v136-training.json';ref=json.loads(refpath.read_text());assert ref['complete'] and hashes==ref['protocol']['source_hashes']
 base_ref=json.loads((ROOT/'training/reports/prefix-memory-v131-training.json').read_text());pool=base_ref['protocol']['pool_indices'];remainder=[i for i in old if i not in set(pool)]
 from training.source_motion_categories import observed_motion
 long=[i for i in vocals if observed_motion(rows[i]['observed'])['equal_attacks']>=8]
 dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)}
 fresh=module('fresh138','scripts/evaluate-future-attacks-v113.py');fr,rr,fv,ft,fs=fresh.prepare()
 stats=module('stats138','scripts/train-vocal-expansion-v128.py').summary
 fit=module('fit138','scripts/fit-source-repeat-subset-v124.py')
 archive=ROOT/'training/research-archives/work-balance-v138';archive.mkdir(exist_ok=False)
 prototype=RelativePitchCodeModel(len(nd),len(nw),'wide')
 frozen_names=[k for k,_ in prototype.named_parameters() if not k.startswith('memory_')]
 auditfile=ROOT/'training/reports/work-exposure-v137.json';audit=json.loads(auditfile.read_text());assert audit['source_hashes']==hashes
 protocol=dict(experiment='v138 work-uniform complete cohort vs cached v136wide position-uniform control',
 seeds=[17,29],updates=512,checkpoints=[0,256,512],batch_size=128,
 reference_path=str(refpath.relative_to(ROOT)),reference_sha256=sha(refpath.read_bytes()),exposure_audit_path=str(auditfile.relative_to(ROOT)),exposure_audit_sha256=sha(auditfile.read_bytes()),
 cached_control='Both v136wide runs, not octave and not favorable seed. Two NEW512update runs, cached controls unchanged. Original common v136initial tensors (zero192code weights), not failed final136weights.',
 frozen_parameter_names=frozen_names,source_hashes=hashes,durations=nd,waits=nw,
 change='Only complete32source stream: uniform shuffled canonical-work slots, then independently shuffled source positions per work with carried tails. Four complete works4096exposures each over512updates, rather than position-uniform BWV1013about13663of16384. Other96old/horn/repeat/Purcell positions and all cohort counts unchanged.',
 sampler='Sort canonical work IDs; full_batches(workIDs,seed+200000,512,32), per-work row streams seeded from first8little-endian SHA256bytes of seed:work string, batch1full shuffled passes. Grouping never reads target, motion, style, prediction or evaluation score. Not collection/genre balance or new composers.',
 domain_tradeoff='Complete cohort includes solo flute, flute+basso continuo and two accompanied vocal lines. Work balance increases accompanied/vocal exposure and decreases BWV1013. Record domains separately; no claim of neutral style change or verified unaccompanied melody quality.',
 initialization='Exact v136common initial model per seed, wide256relative coordinates;210880total/180960memory trainable/29920original frozen. All23774source logits and3raw96prefixes must match cached original start.',
 optimizer='Unchanged fresh AdamW lr.001 decay.01 clip1 memory_ only, original pitch CE+.3other heads. Same65536total source exposures. No new score/target/feature/architecture/decoder or v135motion quota.',
 source_schedule='Old32/horn32/repeat16/Purcell16same seeds/carried tails as136. Complete32uses work-uniform sampling at same seed+200000. Check cached full control hashes, new shared96hashes and planned balanced hashes at256/512against v137before any outcome selection.',
 evaluation='All0,256,512both seeds; all four complete-work TRAINfits/domains, normal cohort retention, actual repeated/exit sources, old/reused validation, all30raw32/96cases and every same24/cycle/directional24/bound/coverage failure. No best seed/early point or new heldout tuning; BoismortierOp40unused.',
 prior_art='v99longer learning improved source fit while loops worsened; v121/v128source expansion mixed. This changes exposure among existing verified whole works only, not a proof larger/balanced corpus solves music. v137shows Bach83.4percent of complete source positions; not83.4percent of all training.',
 hardware='Same v136architecture/64event window/about0.83MiBweights. Existing Linux warm tensor timing only; no Mac/full-request500mscertification.',
 production='No Studio/backend/installer, source rewrite, hard repeat/direction rule, output correction/switching/reranking/retrieval/resampling or background job.',installed=False)
 protocol_path=ROOT/'training/reports/work-balance-v138-protocol.json'
 assert not protocol_path.exists();protocol_path.write_text(json.dumps(protocol,indent=2)+'\n')
 results=[];started=time.time()
 for seed in protocol['seeds']:
  control=next(a for a in ref['results'] if a['seed']==seed and a['variant']=='wide')
  initial=load_file(str(ROOT/f'training/research-archives/relative-code-v136/initial-seed{seed}.safetensors'))
  assert sha(save(initial))==control['initial_state_sha256']
  model=RelativePitchCodeModel(len(nd),len(nw),'wide');model.load_state_dict(initial)
  for name,param in model.named_parameters():param.requires_grad_(name.startswith('memory_'))
  learned=[p for p in model.parameters() if p.requires_grad];assert len(learned)>0
  check=RelativePitchCodeModel(len(nd),len(nw),'wide');check.load_state_dict(initial);check.eval();model.eval()
  with torch.no_grad():
   for at in range(0,len(rows),128):
    x,n,_,_=batch(rows,list(range(at,min(at+128,len(rows)))),views,dv,wv)
    for a,b in zip(model(x,n),check(x,n)):assert torch.equal(a,b)
  with torch.no_grad():
   for k in (0,10,20):
    i=rr[k]['record_index'];out=rollout(model,fr[i],ft[i],fs[i],nd,nw,True,96);expected=control['curve'][0]['cases96'][k];assert out['events']==expected['events'] and out['stopped']==expected['stopped']
  del check
  print('INITIAL VERIFIED',seed,len(rows),'trainable',sum(p.numel() for p in learned),flush=True)
  opt=torch.optim.AdamW(learned,lr=.001,weight_decay=.01)
  common=list(zip(full_batches(old,seed,512,32),full_batches(horn,seed+100000,512,32),full_batches(new,seed+200000,512,32),full_batches(pool,seed+300000,512,16)))
  supp=list(full_batches(vocals,seed+400000,512,16));balanced=list(work_balanced_batches(rows,new,seed+200000,512,32));digest=hashlib.sha256();cdigest=hashlib.sha256();control_digest=hashlib.sha256();curve=[];logs=[];planned=next(a for a in audit['results'] if a['seed']==seed)['schedule_hashes']
  for step in range(513):
   if step in protocol['checkpoints']:
    model.eval();expected=next(p for p in control['curve'] if p['updates']==step)
    assert control_digest.hexdigest()==expected['schedule_sha256']
    if step:
     assert digest.hexdigest()==planned[str(step)]['balanced_schedule_sha256'] and cdigest.hexdigest()==planned[str(step)]['shared96_sha256']
    for name in frozen_names:assert torch.equal(model.state_dict()[name],initial[name])
    path=ROOT/f'training/weights/research/work-balance-v138-seed{seed}-step{step}.safetensors'
    save_file(model.state_dict(),str(path),metadata=dict(architecture='relative-code-v136',encoding='wide',training='work-balance-v138'))
    buf=io.BytesIO();torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),seed=seed,updates=step,protocol=protocol),buf)
    resume=archive/f'seed{seed}-step{step}-resume.pt.gz';resume.write_bytes(gzip.compress(buf.getvalue(),mtime=0))
    if step==0:
     keys=['pool','purcell_long','purcell','old_train_remainder','horn_train','complete_train','old_validation','reserved_source','cases96','summary96','summary32'];metrics={k:expected[k] for k in keys}
    else:
     cases=[dict(roster_index=k,**rollout(model,fr[a['record_index']],ft[a['record_index']],fs[a['record_index']],nd,nw,True,96)) for k,a in enumerate(rr)]
     short=[dict(c,events=c['events'][:32],stopped=c['stopped'] if len(c['events'])<32 else None) for c in cases]
     metrics=dict(pool=fit.subset_metrics(model,rows,pool,views,dv,wv),purcell_long=fit.subset_metrics(model,rows,long,views,dv,wv),purcell=evaluate(model,rows,vocals,views,dv,wv),old_train_remainder=evaluate(model,rows,remainder,views,dv,wv),horn_train=evaluate(model,rows,horn,views,dv,wv),complete_train=evaluate(model,rows,new,views,dv,wv),old_validation=evaluate(model,rows,val,views,dv,wv),reserved_source=evaluate(model,fr,list(range(len(fr))),fv,dv,wv),cases96=cases,summary96=stats(cases),summary32=stats(short))
    curve.append(dict(updates=step,**metrics,weight_path=str(path.relative_to(ROOT)),weight_sha256=sha(path.read_bytes()),resume_archive=str(resume.relative_to(ROOT)),resume_uncompressed_sha256=sha(buf.getvalue()),schedule_sha256=digest.hexdigest(),common_schedule_sha256=cdigest.hexdigest(),control_schedule_sha256=control_digest.hexdigest()))
    print('POINT',seed,step,metrics['purcell_long']['confusion'],metrics['summary96'],flush=True)
   if step==512:break
   (_,a),(_,b),(_,c),(_,d)=common[step];_,e=supp[step];_,replacement=balanced[step];ids=a+b+replacement+d+e
   control_digest.update(json.dumps(a+b+c+d+e,separators=(',',':')).encode()+b'\n')
   digest.update(json.dumps(ids,separators=(',',':')).encode()+b'\n');cdigest.update(json.dumps(a+b+d+e,separators=(',',':')).encode()+b'\n')
   model.train();x,n,y,anchors=batch(rows,ids,views,dv,wv);heads=masked_heads(model,x,n,anchors,'relative')
   loss=sum((1 if k==0 else .3)*F.cross_entropy(h,y[:,k]) for k,h in enumerate(heads));assert torch.isfinite(loss)
   opt.zero_grad();loss.backward();assert all(p.grad is None for name,p in model.named_parameters() if name in frozen_names)
   torch.nn.utils.clip_grad_norm_(learned,1);opt.step()
   if (step+1)%128==0:logs.append(dict(updates=step+1,loss=float(loss.detach())));print('UPDATE',seed,logs[-1],flush=True)
  results.append(dict(seed=seed,variant='work_balanced',parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in learned),initial_state_sha256=sha(save(initial)),initial_source_logits_checked=len(rows),initial_native96_checks=3,curve=curve,loss_logs=logs))
  (ROOT/'training/reports/work-balance-v138-training.json').write_text(json.dumps(dict(protocol=protocol,results=results,complete=len(results)==2,optimizer_updates=512*len(results),seconds=time.time()-started,music_quality_verified=False,installed=False,decision='RESEARCH_ONLY_NO_PROMOTION'),indent=2)+'\n')
if __name__=='__main__':main()
