#!/usr/bin/env python3
"""Two source factors: work balance and real observed-contour replay, no output changes."""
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
 t=module('data139','scripts/train-prefix-memory-v131.py')
 rows,old,horn,val,new,views,_,_,_,ds,ws,nd,nw,hashes,vocals=t.setup()
 references={}
 for name,path in [('position','training/reports/relative-code-v136-training.json'),('balanced','training/reports/work-balance-v138-training.json')]:
  file=ROOT/path;value=json.loads(file.read_text());assert value['complete'] and hashes==value['protocol']['source_hashes'];references[name]=dict(path=path,sha256=sha(file.read_bytes()),report=value)
 assert json.loads((ROOT/'training/reports/work-balance-v138-verification.json').read_text())['all_checks_passed']
 base_ref=json.loads((ROOT/'training/reports/prefix-memory-v131-training.json').read_text());pool=base_ref['protocol']['pool_indices'];remainder=[i for i in old if i not in set(pool)]
 from training.source_motion_categories import observed_motion
 long=[i for i in vocals if observed_motion(rows[i]['observed'])['equal_attacks']>=8]
 contours={name:[i for i in ids if observed_motion(rows[i]['observed'])['step_intervals']>=8] for name,ids in [('old',old),('horn',horn),('complete',new)]}
 assert [len(contours[k]) for k in ('old','horn','complete')]==[13,232,17]
 assert {rows[i]['canonical_work'] for i in contours['complete']}=={'BachJS:BWV1013'}
 dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)}
 fresh=module('fresh139','scripts/evaluate-future-attacks-v113.py');fr,rr,fv,ft,fs=fresh.prepare()
 stats=module('stats139','scripts/train-vocal-expansion-v128.py').summary
 fit=module('fit139','scripts/fit-source-repeat-subset-v124.py')
 archive=ROOT/'training/research-archives/work-contour-v139';archive.mkdir(exist_ok=False)
 prototype=RelativePitchCodeModel(len(nd),len(nw),'wide')
 frozen_names=[k for k,_ in prototype.named_parameters() if not k.startswith('memory_')]
 auditfile=ROOT/'training/reports/work-exposure-v137.json';audit=json.loads(auditfile.read_text());assert audit['source_hashes']==hashes
 protocol=dict(experiment='v139 work-exposure and actual-source contour-replay interaction',
 seeds=[17,29],variants=['position_contour','balanced_contour'],updates=512,checkpoints=[0,256,512],batch_size=128,
 references={k:{z:v[z] for z in ('path','sha256')} for k,v in references.items()},exposure_audit_path=str(auditfile.relative_to(ROOT)),exposure_audit_sha256=sha(auditfile.read_bytes()),
 cached_cells='No-contour position cell=v136wide, no-contour balanced cell=v138. Both seeds/512finals retained. Four NEWcontour runs/2048updates, not eight new runs. All same v136common initial tensors; rejected finals are NOTtraining parents.',
 frozen_parameter_names=frozen_names,source_hashes=hashes,durations=nd,waits=nw,contour_indices=contours,
 factors='Factor1chooses original position-uniform or v138work-uniform complete32stream. Factor2replaces last8of each ordinary32old/horn/complete stream with full shuffled traversal of actual observed>=8step-interval positions within that SAMEcohort. Target category not used for admission. Old repeat16andPurcell16unchanged.',
 interaction_scope='All17complete-contour positions come from BWV1013. Thus adding contour replay changes exact work/domain exposures: in balanced-contour complete32stream first24has6perwork then8Bach, giving14Bach+6each other, NOT8each. A factorial comparison of these sampling procedures, not orthogonal musicological causes or exact work balance retained after replay.',
 source_schedule='Original ordinary/old-repeat/Purcell streams and seeds preserved. Work background uses seed+200000andv138sampler. Contour8streams use seed+500000/+600000/+700000perold/horn/complete, historical v135dose.104common slots versus each corresponding cached cell, total128/cohort counts unchanged;65536exposures/model.',
 initialization='v136common initial wide-code state both seeds,210880total/180960trainable/29920original frozen. All23774source initial logits and3raw96checks equal cached start. No geometric, code/clock, target, vocabulary or decoder changes.',
 optimizer='Fresh AdamW lr.001 decay.01 clip1 memory_ only; same pitch CE+.3other head CE. Pure real source supervision, no generated labels or directional loss/selection.',
 evaluation='All eight fixed512models across four cells/two seeds, all cached/new outcomes and both new256points. Repeat/exit witnesses,262actual contour targets incl legitimate continuation, ordinary/source/work retention, old/reused validation, all30raw32/96prefixes, same24/cycles/directional24/bounds/coverage. No bestcell/seed/earlypoint or new heldout tuning.',
 prior_art='v135no-extra-code contour replay improved source turns but worsened repeat. v138work balancing produced0/60same24but40/60directional24and30/60bounds. Test their joint training under same v136wide architecture, retaining all four cells rather than choosing output candidates. Source operations can interact through exposure by design.',
 hardware='Same bounded64events/about0.83MiBv136wide architecture, existing Linux timing only; no minimum-Mac/full-request500mscertification.',
 production='Research only; no Studio/backend/installer/source rewrite, runtime repeat cap/turn rule, output correction/candidate switching/reranking/retrieval/resampling or background job. No source future attached to generated histories.',installed=False)
 protocol_path=ROOT/'training/reports/work-contour-v139-protocol.json'
 assert not protocol_path.exists();protocol_path.write_text(json.dumps(protocol,indent=2)+'\n')
 results=[];started=time.time()
 for seed in protocol['seeds']:
  for variant in protocol['variants']:
   base='balanced' if variant=='balanced_contour' else 'position';ref=references[base]['report']
   control=next(a for a in ref['results'] if a['seed']==seed and (base=='balanced' or a['variant']=='wide'))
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
   print('INITIAL VERIFIED',seed,variant,len(rows),'trainable',sum(p.numel() for p in learned),flush=True)
   opt=torch.optim.AdamW(learned,lr=.001,weight_decay=.01)
   common=list(zip(full_batches(old,seed,512,32),full_batches(horn,seed+100000,512,32),full_batches(new,seed+200000,512,32),full_batches(pool,seed+300000,512,16)))
   supp=list(full_batches(vocals,seed+400000,512,16));balanced=list(work_balanced_batches(rows,new,seed+200000,512,32));digest=hashlib.sha256();cdigest=hashlib.sha256();control_digest=hashlib.sha256();curve=[];logs=[];targeted={name:list(full_batches(contours[name],seed+offset,512,8)) for name,offset in [('old',500000),('horn',600000),('complete',700000)]}
   for step in range(513):
    if step in protocol['checkpoints']:
     model.eval();expected=next(p for p in control['curve'] if p['updates']==step)
     assert control_digest.hexdigest()==expected['schedule_sha256']

     for name in frozen_names:assert torch.equal(model.state_dict()[name],initial[name])
     path=ROOT/f'training/weights/research/work-contour-v139-{variant}-seed{seed}-step{step}.safetensors'
     save_file(model.state_dict(),str(path),metadata=dict(architecture='relative-code-v136',encoding='wide',training='work-contour-v139',variant=variant))
     buf=io.BytesIO();torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),seed=seed,variant=variant,updates=step,protocol=protocol),buf)
     resume=archive/f'{variant}-seed{seed}-step{step}-resume.pt.gz';resume.write_bytes(gzip.compress(buf.getvalue(),mtime=0))
     if step==0:
      keys=['pool','purcell_long','purcell','old_train_remainder','horn_train','complete_train','old_validation','reserved_source','cases96','summary96','summary32'];metrics={k:expected[k] for k in keys}
     else:
      cases=[dict(roster_index=k,**rollout(model,fr[a['record_index']],ft[a['record_index']],fs[a['record_index']],nd,nw,True,96)) for k,a in enumerate(rr)]
      short=[dict(c,events=c['events'][:32],stopped=c['stopped'] if len(c['events'])<32 else None) for c in cases]
      metrics=dict(pool=fit.subset_metrics(model,rows,pool,views,dv,wv),purcell_long=fit.subset_metrics(model,rows,long,views,dv,wv),purcell=evaluate(model,rows,vocals,views,dv,wv),old_train_remainder=evaluate(model,rows,remainder,views,dv,wv),horn_train=evaluate(model,rows,horn,views,dv,wv),complete_train=evaluate(model,rows,new,views,dv,wv),old_validation=evaluate(model,rows,val,views,dv,wv),reserved_source=evaluate(model,fr,list(range(len(fr))),fv,dv,wv),cases96=cases,summary96=stats(cases),summary32=stats(short))
     metrics=dict(metrics,contours=fit.subset_metrics(model,rows,contours['old']+contours['horn']+contours['complete'],views,dv,wv))
     curve.append(dict(updates=step,**metrics,weight_path=str(path.relative_to(ROOT)),weight_sha256=sha(path.read_bytes()),resume_archive=str(resume.relative_to(ROOT)),resume_uncompressed_sha256=sha(buf.getvalue()),schedule_sha256=digest.hexdigest(),common_schedule_sha256=cdigest.hexdigest(),control_schedule_sha256=control_digest.hexdigest()))
     print('POINT',seed,variant,step,metrics['purcell_long']['confusion'],metrics['summary96'],flush=True)
    if step==512:break
    (_,a),(_,b),(_,c),(_,d)=common[step];_,e=supp[step]
    if base=='balanced':c=balanced[step][1]
    ta=targeted['old'][step][1];tb=targeted['horn'][step][1];tc=targeted['complete'][step][1];ids=a[:24]+ta+b[:24]+tb+c[:24]+tc+d+e
    control_digest.update(json.dumps(a+b+c+d+e,separators=(',',':')).encode()+b'\n')
    digest.update(json.dumps(ids,separators=(',',':')).encode()+b'\n');cdigest.update(json.dumps(a[:24]+b[:24]+c[:24]+d+e,separators=(',',':')).encode()+b'\n')
    model.train();x,n,y,anchors=batch(rows,ids,views,dv,wv);heads=masked_heads(model,x,n,anchors,'relative')
    loss=sum((1 if k==0 else .3)*F.cross_entropy(h,y[:,k]) for k,h in enumerate(heads));assert torch.isfinite(loss)
    opt.zero_grad();loss.backward();assert all(p.grad is None for name,p in model.named_parameters() if name in frozen_names)
    torch.nn.utils.clip_grad_norm_(learned,1);opt.step()
    if (step+1)%128==0:logs.append(dict(updates=step+1,loss=float(loss.detach())));print('UPDATE',seed,variant,logs[-1],flush=True)
   results.append(dict(seed=seed,variant=variant,parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in learned),initial_state_sha256=sha(save(initial)),initial_source_logits_checked=len(rows),initial_native96_checks=3,curve=curve,loss_logs=logs))
   (ROOT/'training/reports/work-contour-v139-training.json').write_text(json.dumps(dict(protocol=protocol,results=results,complete=len(results)==4,optimizer_updates=512*len(results),seconds=time.time()-started,music_quality_verified=False,installed=False,decision='RESEARCH_ONLY_NO_PROMOTION'),indent=2)+'\n')
if __name__=='__main__':main()
