"""Matched source history versus three self-fed past pitches, from TRAIN-fit parents."""
import gzip,importlib.util,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('prep',ROOT/'scripts/prepare-feedback-v347.py');p=importlib.util.module_from_spec(sp);sp.loader.exec_module(p)
e=p.e;t=p.t;R=p.R;A=ROOT/'training/research-archives/feedback-v348';C=Path('/workspace/pretrained-model-cache/feedback-v348');STEPS=600
from training.pitch_feedback_v347 import generated_history,source_features
from training.relative_note_model_v329 import logits
cp=importlib.util.spec_from_file_location('confusion',ROOT/'scripts/audit-repeat-decisions-v344.py');confusion=importlib.util.module_from_spec(cp);cp.loader.exec_module(confusion)

def train_run(model,tensors,main,extra,seed,arm,expected=None,callback=None):
 assert len(main)==len(extra)==STEPS;torch.set_num_threads(4);torch.manual_seed(seed+348000);opt=torch.optim.AdamW(model.parameters(),lr=.0001);trace=dict(losses=[],base_losses=[],extra_losses=[],changed_notes=[],changed_last_notes=[])
 for step,(ids,ei) in enumerate(zip(main,extra)):
  # Both arms generate three pitch-feedback forwards in eval/no-grad. Source timing/velocity retained.
  generated,stats=generated_history(model,tensors,ei);features=source_features(tensors,ei) if arm=='source' else generated
  model.train();opt.zero_grad(set_to_none=True);h,pitch=logits(model,tensors,ids);y=tensors['y'][ids];_,d,w,interval=model.heads(h,y[:,0],y[:,1]);ce=torch.nn.functional.cross_entropy;base=ce(pitch,y[:,0])+.25*(ce(d,y[:,1])+ce(w,y[:,2])+ce(interval,y[:,3]));ep=logits(model,features,list(range(len(ei))))[1];extra_loss=ce(ep,tensors['y'][ei,0]);value=base+.5*extra_loss
  for k,z in [('losses',float(value.detach())),('base_losses',float(base.detach())),('extra_losses',float(extra_loss.detach())),('changed_notes',stats['changed_notes']),('changed_last_notes',stats['changed_last_notes'])]:
   trace[k].append(z)
   if expected is not None:assert z==expected[k][step],(step,k)
  value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
  if callback and (step+1)%100==0:callback(model,opt,step+1,trace)
 return opt,trace

def cohorts(model,records,tensors):return {d+'/'+split:confusion.classify(model,records,tensors,d,split) for d,split in [('old','train'),('old','development'),('new','train'),('new','development'),('solo','train')]}

def gates(source,native,F5,base):
 fail=e.compare(source,native,base['baseline_source'],base['baseline_native'])['failures']
 for domain in ('old','new'):
  q=source['old_TRAIN'][domain]
  if q['repeat_exit']['correct']/q['repeat_exit']['n']<.7:fail.append(domain+'/TRAINexit_below70pct')
  if q['repeat_continue']['correct']/q['repeat_continue']['n']<.9:fail.append(domain+'/TRAINcontinue_below90pct')
 for policy in ('sample','greedy'):
  if F5['summaries'][policy]['generated_same8']>0:fail.append('F5/'+policy+'/generated_same8')
  for key in ('visible_same8','visible_same24'):
   if F5['summaries'][policy][key]>base['baseline_F5']['summaries'][policy][key]:fail.append('F5/'+policy+'/'+key)
 return fail

def main():
 records,vocab,tensors,old_count,*_=e.setup();A.mkdir(exist_ok=True);C.mkdir(exist_ok=True);pre=json.loads((R/'feedback-v347-preparation.json').read_text());pp=json.loads((R/'feedback-v347-protocol.json').read_text());assert pre['complete'] and pre['protocol_sha256']==p.sha(R/'feedback-v347-protocol.json');assert p.sha(ROOT/'training/pitch_feedback_v347.py')==pp['helper_sha256'];assert p.sha(ROOT/'scripts/prepare-feedback-v347.py')==pp['implementation_sha256'];draws=json.loads((R/'solo-expansion-v340-draws.json').read_text());assert p.sha(R/'solo-expansion-v340-draws.json')==pp['base_draws_sha256']
 protocol=dict(date='2026-11-27',seeds=[17,29],arms=['source','feedback'],updates_each=STEPS,lr=.0001,extra_pitch_CE_weight=.5,preparation_sha256=p.sha(R/'feedback-v347-preparation.json'),implementation_sha256=p.sha(Path(__file__)),helper_sha256=pp['helper_sha256'],confusion_sha256=p.sha(ROOT/'scripts/audit-repeat-decisions-v344.py'),frozen_before_candidate_training=True,
  design='Both start from v338 TRAIN-fit union-vocabulary initial states, no teacherKL. Same first600v340expanded main72 full-note CE batches plus extra18TRAINqueries/step. Source uses source history; feedback substitutes last3pastpitches generated sequentially in eval/no-grad, source timings/velocities retained. Both arms execute all feedback-generation forwards and same-shape dropout training forwards. Extra CE only next absolute pitch, no stale source interval targets. All128 pitches remain available.',
  labels='Original source next pitch is an alignment/recovery weak label for edited histories, not an oracle for arbitrary altered melodies; no invented F5 successor. Pitch predictions may be detached argmax for scheduled feedback during TRAIN, raw inference unchanged. Source and feedback rhythm are teacher-forced in augmentation, so this does not address all native timing feedback.',
  gates='Retain initial DEVcorrect/NLL/cohorts/generated+visibleloops, TRAIN exits>=70% and continues>=90% in old/new; no generatedSame8 in F5sample/greedy, visiblecountsnotworsebaseline. Compare feedback vs matchedsource. No local metric is listening/blind/Mac/commercial approval; no automatic installation.',installed=False)
 e.c.t.b.t.role.freeze(R/'feedback-v348-protocol.json',protocol);ph=p.sha(R/'feedback-v348-protocol.json');np=json.loads((R/'macro-native-v325-protocol.json').read_text());cases=np['cases'];names=set(np['greedy_unique_case_names']);unique=[x for x in cases if x['name'] in names];results=[]
 for seed in (17,29):
  base=pre['seeds'][str(seed)];init=p.C/f'seed{seed}-initial.safetensors';assert p.sha(init)==base['initial_sha256'];ep=p.A/base['extra_archive'];assert p.sha(ep)==base['extra_sha256'];extra=json.loads(gzip.decompress(ep.read_bytes()));mainb=[x['expanded'] for x in draws[str(seed)][:STEPS]]
  for arm in ('source','feedback'):
   label=f'{arm}-{seed}';rp=R/f'feedback-v348-{label}.json'
   if rp.exists():
    r=json.loads(rp.read_text());assert r['protocol_sha256']==ph;results.append(r);continue
   model=t.make(vocab,load_file(str(init)))
   def save(m,opt,step,trace):
    save_file({k:v.contiguous() for k,v in m.state_dict().items()},str(C/f'{label}-{step}.safetensors'));torch.save(dict(optimizer=opt.state_dict(),rng=torch.get_rng_state(),step=step,**trace),C/f'{label}-{step}-optimizer.pt');print('TRAIN',label,step,trace['losses'][-1],flush=True)
   opt,trace=train_run(model,tensors,mainb,extra,seed,arm,callback=save);source=e.source_scores(model,records,tensors,old_count);cohort=cohorts(model,records,tensors);native=e.native(model,vocab,cases,unique,A/f'{label}-native.json.gz');F5=t.f5_native(model,vocab,A/f'{label}-F5.json.gz');fail=gates(source,native,F5,base)
   w=C/f'{label}-{STEPS}.safetensors';o=C/f'{label}-{STEPS}-optimizer.pt';backup=A/f'{label}-initial-model-optimizer.tar.gz'
   with tarfile.open(backup,'w:gz') as tf:tf.add(init,arcname='initial.safetensors');tf.add(w,arcname='model.safetensors');tf.add(o,arcname='optimizer.pt')
   r=dict(label=label,arm=arm,seed=seed,updates=STEPS,protocol_sha256=ph,**trace,source=source,repeat_confusion=cohort,native=native,F5=F5,failures=fail,passes_local_gates=not fail,archive=backup.name,archive_sha256=p.sha(backup),initial_sha256=p.sha(init),weights_sha256=p.sha(w),optimizer_sha256=p.sha(o),independent_replay_pending=True,installed=False)
   p.write(rp,r);results.append(r);print('DONE',label,'OLDDEV',cohort['old/development'],'F5',F5['summaries'],'FAIL',fail,flush=True)
 comparisons=[]
 for seed in (17,29):
  a=next(x for x in results if x['seed']==seed and x['arm']=='source');b=next(x for x in results if x['seed']==seed and x['arm']=='feedback');comparisons.append(dict(seed=seed,feedback_vs_source=e.compare(b['source'],b['native'],a['source'],a['native'])))
 p.write(R/'feedback-v348-training.json',dict(complete=True,actual_candidate_updates=2400,independent_replay_pending=True,results=[dict(label=x['label'],report=f"feedback-v348-{x['label']}.json") for x in results],comparisons=comparisons,installed=False,musicality_verified=False))
if __name__=='__main__':main()
