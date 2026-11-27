"""Start from the retained source capability, then compare adaptation with/without KL."""
import gzip,importlib.util,json,subprocess,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load,load_file,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('retention',ROOT/'scripts/train-retain-vocal-v342.py');t=importlib.util.module_from_spec(sp);sp.loader.exec_module(t)
from training.canonical_widen_v338 import canonical_widen
from training.relative_note_model_v329 import logits,score
R=t.R;A=ROOT/'training/research-archives/preserve-before-adapt-v343';C=Path('/workspace/pretrained-model-cache/preserve-before-adapt-v343');STEPS=1152

def initial(seed,vocab):
 teacher,digest=t.teacher_model(seed);state=canonical_widen(teacher.state_dict(),seed);model=t.e.make(vocab,state);return model,teacher,digest

def write_initial(seed,path):
 vocab=json.loads((t.e.DATA/'train-vocabulary.json').read_text());model,_,_=initial(seed,vocab);save_file({k:v.contiguous() for k,v in model.state_dict().items()},str(path))

def initial_check(model,teacher,records,tensors,cache):
 model.eval();teacher.eval();torch.set_num_threads(4);rows=[]
 with torch.inference_mode():
  for start in range(0,len(cache['ids']),256):rows.append(logits(model,tensors,cache['ids'][start:start+256].tolist())[1].log_softmax(-1))
 lp=torch.cat(rows);error=float((lp-cache['logprob']).abs().max());kl=float(torch.nn.functional.kl_div(lp,cache['logprob'],log_target=True,reduction='batchmean'));assert error<3e-5 and abs(kl)<1e-6
 ids=[i for i,r in enumerate(records) if r['metadata']['split']=='development' and r['metadata']['domain']=='old' and r['metadata']['requested_length']==16 and r['metadata']['source_fullhistory_kind']=='repeat_continue']
 a,b=score(model,tensors,ids),score(teacher,tensors,ids);assert a['correct']==b['correct']
 return dict(anchor_rows=len(cache['ids']),max_initial_teacher_logprob_error=error,mean_initial_KL=kl,initial_genuine_correct=a['correct'],teacher_genuine_correct=b['correct'],genuine_n=len(ids),scope='Preserves one reused source capability, not a musically qualified teacher or novel test.')

def gates(source,native,F5,baseline_source,baseline_native,baseline_F5):
 fail=t.e.compare(source,native,baseline_source,baseline_native)['failures']
 for d in ('old','new'):
  a=source['old_TRAIN'][d]
  if a['repeat_exit']['correct']/a['repeat_exit']['n']<.7:fail.append(d+'/TRAINexit_below70pct')
  if a['repeat_continue']['correct']/a['repeat_continue']['n']<.9:fail.append(d+'/TRAINcontinue_below90pct')
  if a['background']['correct']<baseline_source['old_TRAIN'][d]['background']['correct']:fail.append(d+'/TRAINbackground')
 after=sum(x['correct'] for x in source['solo_TRAIN_L16'].values())/19783;before=sum(x['correct'] for x in baseline_source['solo_TRAIN_L16'].values())/19783
 if after<before+.02:fail.append('soloTRAIN_gain_below2pp')
 for policy in ('sample','greedy'):
  for key in ('visible_same8','visible_same24'):
   if F5['summaries'][policy][key]>baseline_F5['summaries'][policy][key]:fail.append('F5/'+policy+'/'+key)
 return fail

def main():
 records,vocab,tensors,old_count,positions,lookup=t.e.setup();A.mkdir(exist_ok=True);C.mkdir(exist_ok=True)
 draws=json.loads((R/'solo-expansion-v340-draws.json').read_text());ids=[i for i,r in enumerate(records[:old_count]) if r['metadata']['split']=='train' and r['metadata']['domain']=='old' and r['metadata']['requested_length'] in (4,8,16) and r['metadata']['source_fullhistory_kind']!='repeat_exit'];assert len(ids)==13803
 index=torch.full((len(records),),-1,dtype=torch.long);index[ids]=torch.arange(len(ids));cache={seed:load_file(str(t.A/f'teacher{seed}.safetensors')) for seed in (17,29)}
 for seed in cache:assert cache[seed]['ids'].tolist()==ids
 previous=json.loads((R/'retain-vocal-v342-protocol.json').read_text())
 p=dict(date='2026-11-27',seeds=[17,29],arms=dict(control=0.,preserve=1.),updates_each=STEPS,lr=.0001,batch=72,
  design='Both start from source-capable v329relative teacher, canonically widened128to256 and TRAIN-only timing union19/18. Full initial state stored and independently regenerated. Same1152expandedv340batches, same supervised objective and oldTRAINnon-exitKL coefficient0/1 as v342. Source ability is present BEFORE adaptation; this is not recovery from v340forgotten students.',
  teacher_selection='Known oldDEVgenuine strengths63/63and62/63, but teacher native outputs fail. Reused DEV guides this research hypothesis, not new blind evidence. No claim teacher is a usable music model. Anchors remain13803TRAIN-onlylongvocalqueries; no DEV/F5/newsolo teacher rows.',
  numerical_preflight='Initial student/teacher cached logprob difference<3e-5, meanKLabs<1e-6; initial oldDEVgenuinecorrect matches teacher. New timing classes alter normalization, initial complete-note output baseline explicitly measured. No cap, repair, hierarchy, inference teacher or reranking.',
  gates='Retain initial oldDEVcorrect/NLL/cohorts/generated+visibleloops, oldTRAINexit>=70%/genuine>=90%/background, newsoloTRAINgain>=2pp, F5visiblecountsnotworse. Compare preserve vs matchedcontrol, and report v340/v342 references separately. Local passes not music/blind/Mac/commercial qualification; no automatic promotion.',
  starting_teachers=previous['teachers'],draws_sha256=t.e.c.t.b.t.role.sha(R/'solo-expansion-v340-draws.json'),vocabulary_sha256=t.e.c.t.b.t.role.sha(t.e.DATA/'train-vocabulary.json'),
  source_implementation_sha256=t.e.c.t.b.t.role.sha(ROOT/'scripts/train-solo-expansion-v340.py'),training_function_sha256=t.e.c.t.b.t.role.sha(ROOT/'scripts/train-retain-vocal-v342.py'),
  widening_sha256=t.e.c.t.b.t.role.sha(ROOT/'training/canonical_widen_v338.py'),implementation_sha256=t.e.c.t.b.t.role.sha(Path(__file__)),frozen_before_training=True,installed=False)
 t.e.c.t.b.t.role.freeze(R/'preserve-before-adapt-v343-protocol.json',p);ph=t.e.c.t.b.t.role.sha(R/'preserve-before-adapt-v343-protocol.json')
 nativep=json.loads((R/'macro-native-v325-protocol.json').read_text());cases=nativep['cases'];names=set(nativep['greedy_unique_case_names']);unique=[x for x in cases if x['name'] in names];results=[]
 for seed in (17,29):
  model,teacher,digest=initial(seed,vocab);assert digest==p['starting_teachers'][str(seed)]['teacher_archive_sha256'];assert t.e.c.t.b.t.role.sha(t.A/f'teacher{seed}.safetensors')==p['starting_teachers'][str(seed)]['cache_sha256']
  init=C/f'seed{seed}-initial.safetensors'
  if not init.exists():save_file({k:v.contiguous() for k,v in model.state_dict().items()},str(init))
  else:assert all(torch.equal(v,load_file(str(init))[k]) for k,v in model.state_dict().items())
  child=C/f'seed{seed}-child-initial.safetensors';subprocess.run([sys.executable,str(Path(__file__).resolve()),'--write-initial',str(seed),str(child)],check=True);assert t.e.c.t.b.t.role.sha(init)==t.e.c.t.b.t.role.sha(child)
  preflight=initial_check(model,teacher,records,tensors,cache[seed]);print('STARTING_CAPABILITY_VERIFIED',seed,preflight,flush=True)
  baseline_source=t.e.source_scores(model,records,tensors,old_count);baseline_native=t.e.native(model,vocab,cases,unique,A/f'seed{seed}-initial-native.json.gz');baseline_F5=t.f5_native(model,vocab,A/f'seed{seed}-initial-F5.json.gz')
  for arm,weight in [('control',0.),('preserve',1.)]:
   label=f'{arm}-{seed}';rp=R/f'preserve-before-adapt-v343-{label}.json'
   if rp.exists():
    r=json.loads(rp.read_text());assert r['protocol_sha256']==ph;results.append(r);continue
   model=t.make(vocab,load_file(str(init)))
   def save(m,o,step,losses,kls,anchor_counts):
    save_file({k:v.contiguous() for k,v in m.state_dict().items()},str(C/f'{label}-{step}.safetensors'));torch.save(dict(optimizer=o.state_dict(),rng=torch.get_rng_state(),step=step,losses=losses,kls=kls,anchor_counts=anchor_counts),C/f'{label}-{step}-optimizer.pt');print('TRAIN',label,step,losses[-1],kls[-1],flush=True)
   opt,trace=t.train_run(model,tensors,[x['expanded'] for x in draws[str(seed)]],seed,weight,cache[seed],index,callback=save)
   source=t.e.source_scores(model,records,tensors,old_count);n=t.e.native(model,vocab,cases,unique,A/f'{label}-native.json.gz');f5=t.f5_native(model,vocab,A/f'{label}-F5.json.gz');fail=gates(source,n,f5,baseline_source,baseline_native,baseline_F5)
   w=C/f'{label}-{STEPS}.safetensors';o=C/f'{label}-{STEPS}-optimizer.pt';backup=A/f'{label}-initial-model-optimizer.tar.gz'
   with tarfile.open(backup,'w:gz') as tar:tar.add(init,arcname='initial.safetensors');tar.add(w,arcname='model.safetensors');tar.add(o,arcname='optimizer.pt')
   r=dict(label=label,seed=seed,arm=arm,weight=weight,protocol_sha256=ph,updates=STEPS,preflight=preflight,cross_process_initial_sha256=t.e.c.t.b.t.role.sha(child),**trace,
    baseline_source=baseline_source,baseline_native=baseline_native,baseline_F5=baseline_F5,source=source,native=n,F5=f5,failures=fail,passes_local_gates=not fail,
    archive=backup.name,archive_sha256=t.e.c.t.b.t.role.sha(backup),initial_sha256=t.e.c.t.b.t.role.sha(init),weights_sha256=t.e.c.t.b.t.role.sha(w),optimizer_sha256=t.e.c.t.b.t.role.sha(o),independent_replay_pending=True,installed=False)
   t.e.c.t.b.t.role.write(rp,r);results.append(r);print('DONE',label,'genuine',source['development']['old']['16']['cohorts']['repeat_continue']['correct'],'FAIL',fail,flush=True)
 comparisons=[]
 for seed in (17,29):
  a=next(r for r in results if r['seed']==seed and r['arm']=='control');b=next(r for r in results if r['seed']==seed and r['arm']=='preserve');comparisons.append(dict(seed=seed,preserve_vs_control=t.e.compare(b['source'],b['native'],a['source'],a['native'])))
 t.e.c.t.b.t.role.write(R/'preserve-before-adapt-v343-training.json',dict(complete=True,actual_candidate_updates=4608,independent_replay_pending=True,results=[dict(label=r['label'],report=f"preserve-before-adapt-v343-{r['label']}.json") for r in results],comparisons=comparisons,installed=False,musicality_verified=False))
if __name__=='__main__':
 if '--write-initial' in sys.argv:write_initial(int(sys.argv[2]),Path(sys.argv[3]))
 else:main()
