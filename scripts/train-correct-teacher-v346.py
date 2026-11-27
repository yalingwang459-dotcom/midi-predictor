"""Correct-only distillation versus per-batch/cohort count-matched random selection."""
import gzip,importlib.util,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load,load_file,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('prep',ROOT/'scripts/prepare-correct-teacher-v345.py');p=importlib.util.module_from_spec(sp);sp.loader.exec_module(p)
s=p.s;t=s.t;e=t.e;R=s.R;A=ROOT/'training/research-archives/correct-teacher-v346';C=Path('/workspace/pretrained-model-cache/correct-teacher-v346');STEPS=1152
cp=importlib.util.spec_from_file_location('confusion',ROOT/'scripts/audit-repeat-decisions-v344.py');confusion=importlib.util.module_from_spec(cp);cp.loader.exec_module(confusion)
from training.relative_note_model_v329 import logits

def train_run(model,tensors,batches,masks,seed,arm,cache,index,expected=None,callback=None):
 torch.set_num_threads(4);torch.manual_seed(seed+342000);opt=torch.optim.AdamW(model.parameters(),lr=.0001);trace=dict(losses=[],kls=[],anchor_counts=[],selected_counts=[])
 for step,(ids,mask) in enumerate(zip(batches,masks)):
  model.train();opt.zero_grad(set_to_none=True);h,pitch=logits(model,tensors,ids);y=tensors['y'][ids];_,d,w,interval=model.heads(h,y[:,0],y[:,1]);ce=torch.nn.functional.cross_entropy;base=ce(pitch,y[:,0])+.25*(ce(d,y[:,1])+ce(w,y[:,2])+ce(interval,y[:,3]))
  mapped=index[ids];valid=mapped>=0;selected=mask[arm];assert bool(valid.any()) and all(bool(valid[j]) for j in selected)
  # Original eligible denominator: filtering must not amplify remaining anchors.
  kl=torch.nn.functional.kl_div(pitch[selected].log_softmax(-1),cache['logprob'][mapped[selected]],reduction='none',log_target=True).sum()/valid.sum() if selected else pitch.sum()*0
  value=base+kl
  for k,v in [('losses',float(value.detach())),('kls',float(kl.detach())),('anchor_counts',int(valid.sum())),('selected_counts',len(selected))]:
   trace[k].append(v)
   if expected is not None:assert v==expected[k][step],(step,k)
  value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
  if callback and (step+1)%192==0:callback(model,opt,step+1,trace)
 return opt,trace

def cohorts(model,records,tensors):
 return {d+'/'+split:confusion.classify(model,records,tensors,d,split) for d,split in [('old','train'),('old','development'),('new','train'),('new','development'),('solo','train')]}

def gates(source,native,F5,base,cohort):
 fail=s.gates(source,native,F5,base['baseline_source'],base['baseline_native'],base['baseline_F5'])
 c=cohort['old/development']
 if c['repeat_recall']<.9:fail.append('old/DEV/repeat_recall_below90pct')
 if c['exit_change_recall']<.7:fail.append('old/DEV/change_recall_below70pct')
 return fail

def main():
 records,vocab,tensors,old_count,*_=e.setup();A.mkdir(exist_ok=True);C.mkdir(exist_ok=True)
 prep=json.loads((R/'correct-teacher-v345-preparation.json').read_text());assert prep['implementation_sha256']==p.sha(ROOT/'scripts/prepare-correct-teacher-v345.py');drawpath=R/'solo-expansion-v340-draws.json';assert p.sha(drawpath)==prep['draws_sha256'];draws=json.loads(drawpath.read_text())
 protocol=dict(date='2026-11-27',updates_each=STEPS,seeds=[17,29],arms=['matched','correct'],lr=.0001,KL_coefficient=1.,preparation_sha256=p.sha(R/'correct-teacher-v345-preparation.json'),implementation_sha256=p.sha(Path(__file__)),previous_training_sha256=p.sha(ROOT/'scripts/train-preserve-before-adapt-v343.py'),confusion_sha256=p.sha(ROOT/'scripts/audit-repeat-decisions-v344.py'),frozen_before_candidate_training=True,
  design='Same v343 full initial states, same1152expandedbatches and freshoptimizer/dropoutseed342000. Correct mask selects oldTRAINnonexitlength4/8/16 anchors whose cached teacher top1 equals true nextpitch. Matched mask selects equal occurrence counts per cohort/length per batch using separate Pythonrng345000. KL sums selected queries divided by ALLoriginaleligiblequeries, not numberselected. Different masks have equal coefficient/count exposure, not identical gradients. No inference changes.',
  references='v343 control/noKL and fullpreserve are already trained, not counted again. Same initial bytes and source/native baselines, referenced via reportSHA. Fullpreserve uses original full-anchor batchmean; this is a historical reference, matched mask is the direct same-formula control.',
  limits='Training-only label-aware selection, not leaked future at inference. Teacher correct top1 does not certify its soft distribution, rhythm, style or musicality. No new corpus. DEV/F5 repeatedly inspected, not blind. No automatic promotion.',gates='Keep all v343 local source/native/F5 gates; additionally oldDEV repeat recall>=90% AND binary change recall>=70%. Changed wrongpitch is not music success; exactnextpitch reported separately.',
  previous_reports={str(seed):{arm:p.sha(R/f'preserve-before-adapt-v343-{arm}-{seed}.json') for arm in ('control','preserve')} for seed in (17,29)},installed=False)
 e.c.t.b.t.role.freeze(R/'correct-teacher-v346-protocol.json',protocol);ph=p.sha(R/'correct-teacher-v346-protocol.json');nativep=json.loads((R/'macro-native-v325-protocol.json').read_text());cases=nativep['cases'];names=set(nativep['greedy_unique_case_names']);unique=[x for x in cases if x['name'] in names];results=[]
 for seed in (17,29):
  base=json.loads((R/f'preserve-before-adapt-v343-control-{seed}.json').read_text());archive=s.A/base['archive'];assert p.sha(archive)==base['archive_sha256']
  with tarfile.open(archive) as tf:ib=tf.extractfile('initial.safetensors').read()
  initial=C/f'seed{seed}-initial.safetensors';initial.write_bytes(ib);assert p.sha(initial)==base['initial_sha256'];cachepath=t.A/f'teacher{seed}.safetensors';assert p.sha(cachepath)==prep['teacher_cache_sha256'][str(seed)];cache=load_file(str(cachepath));index=torch.full((len(records),),-1,dtype=torch.long);index[cache['ids']]=torch.arange(len(cache['ids']))
  info=prep['seeds'][str(seed)];maskpath=p.A/info['archive'];assert p.sha(maskpath)==info['sha256'];maskdata=json.loads(gzip.decompress(maskpath.read_bytes()));batches=[x['expanded'] for x in draws[str(seed)]];assert len(batches)==len(maskdata['rows'])==STEPS
  for arm in ('matched','correct'):
   label=f'{arm}-{seed}';rp=R/f'correct-teacher-v346-{label}.json'
   if rp.exists():
    r=json.loads(rp.read_text());assert r['protocol_sha256']==ph;results.append(r);continue
   model=t.make(vocab,load(ib))
   def save(m,opt,step,trace):
    save_file({k:v.contiguous() for k,v in m.state_dict().items()},str(C/f'{label}-{step}.safetensors'));torch.save(dict(optimizer=opt.state_dict(),rng=torch.get_rng_state(),step=step,**trace),C/f'{label}-{step}-optimizer.pt');print('TRAIN',label,step,trace['losses'][-1],trace['kls'][-1],flush=True)
   opt,trace=train_run(model,tensors,batches,maskdata['rows'],seed,arm,cache,index,callback=save)
   source=e.source_scores(model,records,tensors,old_count);cohort=cohorts(model,records,tensors);native=e.native(model,vocab,cases,unique,A/f'{label}-native.json.gz');F5=t.f5_native(model,vocab,A/f'{label}-F5.json.gz');fail=gates(source,native,F5,base,cohort)
   weights=C/f'{label}-{STEPS}.safetensors';optimizer=C/f'{label}-{STEPS}-optimizer.pt';backup=A/f'{label}-initial-model-optimizer.tar.gz'
   with tarfile.open(backup,'w:gz') as tf:tf.add(initial,arcname='initial.safetensors');tf.add(weights,arcname='model.safetensors');tf.add(optimizer,arcname='optimizer.pt')
   r=dict(label=label,arm=arm,seed=seed,updates=STEPS,protocol_sha256=ph,**trace,source=source,repeat_confusion=cohort,native=native,F5=F5,failures=fail,passes_local_gates=not fail,archive=backup.name,archive_sha256=p.sha(backup),initial_sha256=p.sha(initial),weights_sha256=p.sha(weights),optimizer_sha256=p.sha(optimizer),independent_replay_pending=True,installed=False)
   p.write(rp,r);results.append(r);print('DONE',label,cohort['old/development'],'FAIL',fail,flush=True)
 comparisons=[]
 for seed in (17,29):
  a=next(r for r in results if r['seed']==seed and r['arm']=='matched');b=next(r for r in results if r['seed']==seed and r['arm']=='correct');comparisons.append(dict(seed=seed,correct_vs_matched=e.compare(b['source'],b['native'],a['source'],a['native'])))
 p.write(R/'correct-teacher-v346-training.json',dict(complete=True,actual_candidate_updates=4608,previous_training_references_reused_not_new_updates=True,independent_replay_pending=True,results=[dict(label=r['label'],report=f"correct-teacher-v346-{r['label']}.json") for r in results],comparisons=comparisons,installed=False,musicality_verified=False))
if __name__=='__main__':main()
