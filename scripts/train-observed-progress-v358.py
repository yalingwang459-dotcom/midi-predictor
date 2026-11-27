"""Matched zero/observed progress, single-note raw decoding without repetition edits."""
import gzip,hashlib,importlib.util,itertools,json,sys,tarfile
from fractions import Fraction as Q
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('prep',ROOT/'scripts/prepare-observed-progress-v357.py');p=importlib.util.module_from_spec(sp);sp.loader.exec_module(p)
e=p.e;R=p.R;A=ROOT/'training/research-archives/observed-progress-v358';C=Path('/workspace/pretrained-model-cache/observed-progress-v358');STEPS=600
from training.observed_progress_v357 import history_progress
from training.macro_note_model_v324 import note_arrays,qfloat
from training.studio_task_learning import flags

def generate(model,case,vocab,policy,steps=24):
 history=[]
 for on,off in zip(case['events'][::2],case['events'][1::2]):history.append(dict(pitch=on['pitch'],velocity=on['vel'],wait_quarters=str(Q(str(on['time']))*Q(4,3)) if history else '0',duration_quarters=str(Q(str(off['time']))*Q(4,3))))
 rng=torch.Generator().manual_seed(case['seed']);pairs=[]
 def choose(z):return int(z.argmax(-1)) if policy=='greedy' else int(torch.multinomial(z.softmax(-1)[0],1,generator=rng))
 with torch.inference_mode():
  for _ in range(steps):
   pitch,interval,numeric,length=note_arrays(history);h=model.encode(pitch[None],interval[None],numeric[None],torch.tensor([length]),progress=history_progress(history));chosen=choose(model.pitch_logits(h,torch.tensor([history[-1]['pitch']])));c=h+model.next_pitch(torch.tensor([chosen]));d=choose(model.duration(c.tanh()));w=choose(model.wait((c+model.duration_emb(torch.tensor([d]))).tanh()));duration=vocab['duration_quarters'][d];wait=vocab['wait_quarters'][w];velocity=history[-1]['velocity'];pairs.append(dict(on=dict(inst=1,pitch=chosen,vel=velocity,time=qfloat(wait)*.75),off=dict(inst=1,pitch=chosen,vel=0,time=qfloat(duration)*.75)));history.append(dict(pitch=chosen,velocity=velocity,wait_quarters=wait,duration_quarters=duration))
 return dict(name=case['name'],suite=case['suite'],mode=policy,pairs=pairs,flags=flags([x['on']['pitch'] for x in pairs]))

def native(model,vocab,cases,unique,path):
 model.eval();torch.set_num_threads(1);data={policy:[e.attach(generate(model,case,vocab,policy),case) for case in (cases if policy=='sample' else unique)] for policy in ('sample','greedy')};path.write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0));summaries=[]
 for policy,rows in data.items():
  for suite in ('primary80','short30'):
   rr=[r for r in rows if r['suite']==suite];summaries.append(dict(policy=policy,suite=suite,n=len(rr),flags={k:sum(r['flags'][k] for r in rr) for k in ('same4','same8','alternating8')},visible={k:sum(r['visible'][k] for r in rr) for k in ('same8_touching_generated','same24_touching_generated','alternating8_touching_generated')},max_visible_same=max(r['visible']['longest_same_run_touching_generated'] for r in rr)))
 return dict(archive=path.name,sha256=p.sha(path),summaries=summaries)

def f5_cases():
 sp=importlib.util.spec_from_file_location('f5',ROOT/'scripts/audit-f5-visible-v341.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m.cases()

def F5(model,vocab,path):
 model.eval();torch.set_num_threads(1);data={policy:[e.attach(generate(model,c,vocab,policy),c) for c in f5_cases() if policy=='sample' or c['seed']==17] for policy in ('sample','greedy')};path.write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0));summary={policy:dict(n=len(rows),generated_same8=sum(x['flags']['same8'] for x in rows),visible_same8=sum(x['visible']['same8_touching_generated'] for x in rows),visible_same24=sum(x['visible']['same24_touching_generated'] for x in rows),max_visible_same=max(x['visible']['longest_same_run_touching_generated'] for x in rows)) for policy,rows in data.items()};return dict(archive=path.name,sha256=p.sha(path),summaries=summary)

def probe_cases():
 return [dict(name=f'P{pitch}-L{length}',suite='progress64',seed=17,events=[e for _ in range(length) for e in (dict(inst=1,pitch=pitch,vel=80,time=0.),dict(inst=1,pitch=pitch,vel=0,time=.75))]) for pitch in (60,77) for length in (1,2,4,24)]

def maximum(info):
 data=json.loads(gzip.decompress((A/info['archive']).read_bytes()));return {policy:max(max(len(list(g)) for _,g in itertools.groupby([x['on']['pitch'] for x in r['pairs']])) for r in rows) for policy,rows in data.items()}

def probes(model,vocab,path):
 model.eval();torch.set_num_threads(1);data=[e.attach(generate(model,c,vocab,'greedy',64),c) for c in probe_cases()];path.write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0));m=max(max(len(list(g)) for _,g in itertools.groupby([x['on']['pitch'] for x in r['pairs']])) for r in data);return dict(archive=path.name,sha256=p.sha(path),max_generated_same=m,cases24=sum(any(len(list(g))>=24 for _,g in itertools.groupby([x['on']['pitch'] for x in r['pairs']])) for r in data),n=8)

def gates(source,native_info,f5,curve,probe,base,maxima):
 fail=p.prior.p.previous.oldtrial.gates(source,native_info,f5,dict(baseline_source=base['source'],baseline_native=base['native'],baseline_F5=base['F5']))
 comparison=p.prior.p.previous.curve_comparison(curve,base['length_curve'],0.)
 for d,r in comparison.items():
  if r['after_correct']<r['before_correct']:fail.append(d+'/sparsecurve/correct')
  if not r['nll_not_worse']:fail.append(d+'/sparsecurve/NLL')
 for policy,x in maxima.items():
  if x>=24:fail.append('ordinary/'+policy+'/generated24')
 if probe['cases24']:fail.append('progress64/generated24')
 return fail

def main():
 records,vocab,tensors,old_count,*_=e.setup();A.mkdir(exist_ok=True);C.mkdir(exist_ok=True);pre=json.loads((R/'observed-progress-v357-preparation.json').read_text());pp=json.loads((R/'observed-progress-v357-protocol.json').read_text());assert pre['protocol_sha256']==p.sha(R/'observed-progress-v357-protocol.json');assert pp['implementation_sha256']==p.sha(ROOT/'scripts/prepare-observed-progress-v357.py') and pp['model_sha256']==p.sha(ROOT/'training/observed_progress_v357.py');draws=json.loads((R/'solo-expansion-v340-draws.json').read_text());extras={};mains={}
 for seed in (17,29):
  mains[str(seed)]=[x['expanded'] for x in draws[str(seed)][600:]]+[x['expanded'] for x in draws[str(seed)][:48]];extras[str(seed)]=p.prior.p.extra_draws(records,tensors,seed+4000)
 data_path=A/'draws.json.gz';data_path.write_bytes(gzip.compress(json.dumps(dict(main=mains,extra=extras),separators=(',',':')).encode(),mtime=0));protocol=dict(date='2026-11-27',seeds=[17,29],arms=['zero','progress'],updates_each=600,lr=.0001,preparation_sha256=p.sha(R/'observed-progress-v357-preparation.json'),implementation_sha256=p.sha(Path(__file__)),model_sha256=pp['model_sha256'],draws_sha256=p.sha(data_path),source_sampler_sha256=p.sha(ROOT/'scripts/prepare-added-lengths-v353.py'),training_function_sha256=p.sha(ROOT/'scripts/train-added-lengths-v354.py'),frozen_before_candidate_training=True,
  design='Resume same354sparse parent perseed with512zero progressweights in BOTHarms. Zero ignores observedprogress; treatment adds learned projection of log1p(run count/time) to final state. Source uses supplied view only, runtime complete observedpast run, unbounded; counts aboveTRAINmax12 extrapolate. Same600 main72 next552+wrap48v340draws, same new18sparseextras/step seeded357000, main fullweight1+extra.25 as354, fresh AdamW1e-4/dropoutseed354000+step. No extra loss/target/pruning/repair; only2causal inputfeatures enabled.',
  gates='Keep own354parent source/NLL/cohorts/ordinary+visibleloops, TRAINexit>=70%/continue>=90%, F5generatedSame8zero. No sparsecurve correct/NLL regression. No new24same in ordinarysample/greedy or8unlabelled64stepC4/F5probes. Compare both seeds to matchedzero arm; no automatic music/Mac/blind/commercial approval. Initial parent itself is unqualified. Known v255/v204 failures remain; no novel-cure claim.',installed=False)
 e.c.t.b.t.role.freeze(R/'observed-progress-v358-protocol.json',protocol);ph=p.sha(R/'observed-progress-v358-protocol.json');np=json.loads((R/'macro-native-v325-protocol.json').read_text());cases=np['cases'];names=set(np['greedy_unique_case_names']);unique=[x for x in cases if x['name'] in names];full=p.prior.p.previous.full_indices(records);results=[]
 for seed in (17,29):
  base=json.loads((R/f'added-lengths-v354-sparse-{seed}.json').read_text());initial=p.C/f'seed{seed}-initial.safetensors';assert p.sha(initial)==pre['seeds'][str(seed)]['initial_sha256'];model=p.make(vocab,load_file(str(initial)),True);assert e.source_scores(model,records,tensors,old_count)==base['source'];bn=native(model,vocab,cases,unique,A/f'seed{seed}-initial-native.json.gz');bf=F5(model,vocab,A/f'seed{seed}-initial-F5.json.gz');bp=probes(model,vocab,A/f'seed{seed}-initial-probes.json.gz')
  for old,new in [(base['native'],bn),(base['F5'],bf)]:assert json.loads(gzip.decompress((p.prior.A/old['archive']).read_bytes()))==json.loads(gzip.decompress((A/new['archive']).read_bytes()))
  for arm in ('zero','progress'):
   label=f'{arm}-{seed}';rp=R/f'observed-progress-v358-{label}.json'
   if rp.exists():
    r=json.loads(rp.read_text());assert r['protocol_sha256']==ph;results.append(r);continue
   model=p.make(vocab,load_file(str(initial)),arm=='progress')
   def save(m,opt,step,trace):
    save_file({k:v.contiguous() for k,v in m.state_dict().items()},str(C/f'{label}-{step}.safetensors'));torch.save(dict(optimizer=opt.state_dict(),rng=torch.get_rng_state(),step=step,**trace),C/f'{label}-{step}-optimizer.pt');print('TRAIN',label,step,trace['losses'][-1],flush=True)
   opt,trace=p.prior.train_run(model,tensors,mains[str(seed)],extras[str(seed)],seed,arm,callback=save);source=e.source_scores(model,records,tensors,old_count);cohort=p.prior.p.previous.oldtrial.cohorts(model,records,tensors);curve=p.prior.p.p.curve(model,records,tensors,full);ni=native(model,vocab,cases,unique,A/f'{label}-native.json.gz');fi=F5(model,vocab,A/f'{label}-F5.json.gz');probe=probes(model,vocab,A/f'{label}-probes.json.gz');mx=maximum(ni);fail=gates(source,ni,fi,curve,probe,base,mx);w=C/f'{label}-600.safetensors';o=C/f'{label}-600-optimizer.pt';backup=A/f'{label}-initial-model-optimizer.tar.gz'
   with tarfile.open(backup,'w:gz') as tf:tf.add(initial,arcname='initial.safetensors');tf.add(w,arcname='model.safetensors');tf.add(o,arcname='optimizer.pt')
   r=dict(label=label,seed=seed,arm=arm,updates=600,protocol_sha256=ph,**trace,source=source,repeat_confusion=cohort,length_curve=curve,native=ni,F5=fi,probes=probe,max_generated_same=mx,progress_weight_norm=float(model.progress.weight.norm()),baseline_native=bn,baseline_F5=bf,baseline_probes=bp,failures=fail,passes_local_gates=not fail,archive=backup.name,archive_sha256=p.sha(backup),initial_sha256=p.sha(initial),weights_sha256=p.sha(w),optimizer_sha256=p.sha(o),independent_replay_pending=True,installed=False);p.write(rp,r);results.append(r);print('DONE',label,'MAX',mx,'PROBE',probe,'FAIL',fail,flush=True)
 comparisons=[]
 for seed in (17,29):
  a=next(x for x in results if x['seed']==seed and x['arm']=='zero');b=next(x for x in results if x['seed']==seed and x['arm']=='progress');comparisons.append(dict(seed=seed,progress_vs_zero=e.compare(b['source'],b['native'],a['source'],a['native']),sparse_curve_progress_vs_zero=p.prior.p.previous.curve_comparison(b['length_curve'],a['length_curve'],0.),per_step_rng_end_states_equal=a['rng_sha256']==b['rng_sha256']))
 p.write(R/'observed-progress-v358-training.json',dict(complete=True,actual_candidate_updates=2400,independent_replay_pending=True,results=[dict(label=x['label'],report=f"observed-progress-v358-{x['label']}.json") for x in results],comparisons=comparisons,installed=False,musicality_verified=False))
if __name__=='__main__':main()
