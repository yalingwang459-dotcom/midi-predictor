"""Matched added authentic contexts without reducing the original six-length objective."""
import gzip,hashlib,importlib.util,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('prep',ROOT/'scripts/prepare-added-lengths-v353.py');p=importlib.util.module_from_spec(sp);sp.loader.exec_module(p)
e=p.e;t=p.t;R=p.R;A=ROOT/'training/research-archives/added-lengths-v354';C=Path('/workspace/pretrained-model-cache/added-lengths-v354');STEPS=600
from training.authentic_lengths_v350 import crop
from training.relative_note_model_v329 import logits

def objective(model,features,y):
 h,pitch=logits(model,features,list(range(len(y))));_,d,w,interval=model.heads(h,y[:,0],y[:,1]);ce=torch.nn.functional.cross_entropy
 return ce(pitch,y[:,0])+.25*(ce(d,y[:,1])+ce(w,y[:,2])+ce(interval,y[:,3]))

def train_run(model,tensors,main,extra,seed,arm,expected=None,callback=None):
 assert len(main)==len(extra)==600;torch.set_num_threads(4);opt=torch.optim.AdamW(model.parameters(),lr=.0001);trace={k:[] for k in ('losses','base_losses','extra_losses','main_tokens','extra_tokens','rng_sha256')}
 for step,(ids,row) in enumerate(zip(main,extra)):
  torch.manual_seed(seed+354000+step);model.train();opt.zero_grad(set_to_none=True);features={k:tensors[k][ids] for k in ('pitch','interval','numeric','lengths')};base=objective(model,features,tensors['y'][ids]);lengths=[8]*18 if arm=='eight' else row['lengths'];ex=crop(tensors,row['ids'],lengths);extra_loss=objective(model,ex,tensors['y'][row['ids']]);value=base+.25*extra_loss;value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
  for k,z in [('losses',float(value.detach())),('base_losses',float(base.detach())),('extra_losses',float(extra_loss.detach())),('main_tokens',int(features['lengths'].sum())),('extra_tokens',int(ex['lengths'].sum())),('rng_sha256',hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest())]:
   trace[k].append(z)
   if expected is not None:assert z==expected[k][step],(step,k)
  if callback and (step+1)%100==0:callback(model,opt,step+1,trace)
 return opt,trace

def generated_max(info):
 import itertools
 data=json.loads(gzip.decompress((A/info['archive']).read_bytes()));assert p.sha(A/info['archive'])==info['sha256']
 return {policy:max(max(len(list(g)) for _,g in itertools.groupby([z['on']['pitch'] for z in r['pairs']])) for r in rows) for policy,rows in data.items()}

def gates(source,native,F5,curve,base,initial_curve,maximum):
 fail=p.previous.gates(source,native,F5,curve,base,initial_curve)
 for policy,m in maximum.items():
  if m>=24:fail.append('ordinary/'+policy+'/generated24')
 return fail

def main():
 records,vocab,tensors,old_count,*_=e.setup();A.mkdir(exist_ok=True);C.mkdir(exist_ok=True);pre=json.loads((R/'added-lengths-v353-preparation.json').read_text());pp=json.loads((R/'added-lengths-v353-protocol.json').read_text());assert pre['protocol_sha256']==p.sha(R/'added-lengths-v353-protocol.json');assert pp['implementation_sha256']==p.sha(ROOT/'scripts/prepare-added-lengths-v353.py');assert pp['crop_helper_sha256']==p.sha(ROOT/'training/authentic_lengths_v350.py');oldpre=json.loads((R/'feedback-v347-preparation.json').read_text());curvebase=json.loads((R/'authentic-lengths-v350-preparation.json').read_text());draws=json.loads((R/'solo-expansion-v340-draws.json').read_text());assert pp['draws_sha256']==p.sha(R/'solo-expansion-v340-draws.json');full=p.previous.full_indices(records)
 protocol=dict(date='2026-11-27',seeds=[17,29],arms=['eight','sparse'],updates_each=600,lr=.0001,extra_fullnote_weight=.25,preparation_sha256=p.sha(R/'added-lengths-v353-preparation.json'),implementation_sha256=p.sha(Path(__file__)),baseline_report_sha256=p.sha(R/'feedback-v347-preparation.json'),baseline_curve_sha256=p.sha(R/'authentic-lengths-v350-preparation.json'),inherited_gate_sha256=p.sha(ROOT/'scripts/train-lengths-v351.py'),frozen_before_candidate_training=True,
  design='Both same v338initials, first600expandedv340 main72 unchanged fullweight1, plus extra18same sourcepositions from TRAINhistories16long,6perdomain. Control suffix8, sparse genuine5,6,7,9..15 matched144extra note tokens perstep. Same main andextra fullnote objective, extra coefficient.25, no teacher/self-feedback/artificial targets/inference change. Gradientclipping can still couple components; mainweightpreserved does not guarantee unchanged learned behavior. Perstepseed354000+step.',
  gates='Allv351source/native/F5/sparsecurve gates including2ppgain andNLLnotworse vsinitial ANDmatchedcontrol bothdomains/seeds. Explicit zero model-created24-note same runs across ordinary sample/greedy traces, not only F5; keep reasonable repeats. DEV/views reused, no blind/Mac/listening/commercialapproval or automaticinstallation.',installed=False)
 e.c.t.b.t.role.freeze(R/'added-lengths-v354-protocol.json',protocol);ph=p.sha(R/'added-lengths-v354-protocol.json');np=json.loads((R/'macro-native-v325-protocol.json').read_text());cases=np['cases'];names=set(np['greedy_unique_case_names']);unique=[x for x in cases if x['name'] in names];results=[]
 for seed in (17,29):
  prep=pre['seeds'][str(seed)];base=oldpre['seeds'][str(seed)];initial=p.C/f'seed{seed}-initial.safetensors';assert p.sha(initial)==prep['initial_sha256']==base['initial_sha256'];path=p.A/prep['extra_archive'];assert p.sha(path)==prep['extra_sha256'];extra=json.loads(gzip.decompress(path.read_bytes()));mainb=[x['expanded'] for x in draws[str(seed)][:600]]
  for arm in ('eight','sparse'):
   label=f'{arm}-{seed}';rp=R/f'added-lengths-v354-{label}.json'
   if rp.exists():
    r=json.loads(rp.read_text());assert r['protocol_sha256']==ph;results.append(r);continue
   model=t.make(vocab,load_file(str(initial)))
   def save(m,opt,step,trace):
    save_file({k:v.contiguous() for k,v in m.state_dict().items()},str(C/f'{label}-{step}.safetensors'));torch.save(dict(optimizer=opt.state_dict(),rng=torch.get_rng_state(),step=step,**trace),C/f'{label}-{step}-optimizer.pt');print('TRAIN',label,step,trace['losses'][-1],flush=True)
   opt,trace=train_run(model,tensors,mainb,extra,seed,arm,callback=save);source=e.source_scores(model,records,tensors,old_count);cohort=p.previous.oldtrial.cohorts(model,records,tensors);curve=p.p.curve(model,records,tensors,full);native=e.native(model,vocab,cases,unique,A/f'{label}-native.json.gz');F5=t.f5_native(model,vocab,A/f'{label}-F5.json.gz');maximum=generated_max(native);fail=gates(source,native,F5,curve,base,curvebase['seeds'][str(seed)]['baseline_curve'],maximum);w=C/f'{label}-600.safetensors';o=C/f'{label}-600-optimizer.pt';backup=A/f'{label}-initial-model-optimizer.tar.gz'
   with tarfile.open(backup,'w:gz') as tf:tf.add(initial,arcname='initial.safetensors');tf.add(w,arcname='model.safetensors');tf.add(o,arcname='optimizer.pt')
   r=dict(label=label,seed=seed,arm=arm,updates=600,protocol_sha256=ph,**trace,source=source,repeat_confusion=cohort,length_curve=curve,native=native,F5=F5,max_generated_same=maximum,failures=fail,passes_local_gates=not fail,archive=backup.name,archive_sha256=p.sha(backup),initial_sha256=p.sha(initial),weights_sha256=p.sha(w),optimizer_sha256=p.sha(o),independent_replay_pending=True,installed=False);p.write(rp,r);results.append(r);print('DONE',label,'MAX',maximum,'SPARSE',p.previous.curve_comparison(curve,curvebase['seeds'][str(seed)]['baseline_curve']),'FAIL',fail,flush=True)
 comparisons=[]
 for seed in (17,29):
  a=next(x for x in results if x['seed']==seed and x['arm']=='eight');b=next(x for x in results if x['seed']==seed and x['arm']=='sparse');assert a['main_tokens']==b['main_tokens'] and a['extra_tokens']==b['extra_tokens'];comparisons.append(dict(seed=seed,sparse_vs_eight=e.compare(b['source'],b['native'],a['source'],a['native']),sparse_curve_vs_eight=p.previous.curve_comparison(b['length_curve'],a['length_curve']),per_step_rng_end_states_equal=a['rng_sha256']==b['rng_sha256']))
 p.write(R/'added-lengths-v354-training.json',dict(complete=True,actual_candidate_updates=2400,independent_replay_pending=True,results=[dict(label=x['label'],report=f"added-lengths-v354-{x['label']}.json") for x in results],comparisons=comparisons,installed=False,musicality_verified=False))
if __name__=='__main__':main()
