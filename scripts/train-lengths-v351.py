"""Same positions, targets, updates and per-batch input-note tokens; broaden real lengths."""
import gzip,hashlib,importlib.util,json,math,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('prep',ROOT/'scripts/prepare-lengths-v350.py');p=importlib.util.module_from_spec(sp);sp.loader.exec_module(p)
e=p.e;t=p.t;R=p.R;A=ROOT/'training/research-archives/authentic-lengths-v351';C=Path('/workspace/pretrained-model-cache/authentic-lengths-v351');STEPS=600;SPARSE=(5,6,7,9,10,11,12,13,14,15)
cp=importlib.util.spec_from_file_location('oldtrial',ROOT/'scripts/train-feedback-v348.py');oldtrial=importlib.util.module_from_spec(cp);cp.loader.exec_module(oldtrial)
from training.authentic_lengths_v350 import crop,full_indices
from training.relative_note_model_v329 import logits

def curve_comparison(after,before,gain=.02):
 out={}
 for d in ('old','new'):
  a=[after[d][str(l)] for l in SPARSE];b=[before[d][str(l)] for l in SPARSE];n=sum(x['n'] for x in a);assert n==sum(x['n'] for x in b);ca=sum(x['correct'] for x in a);cb=sum(x['correct'] for x in b);na=sum(x['n']*x['pitch_nll'] for x in a)/n;nb=sum(x['n']*x['pitch_nll'] for x in b)/n
  out[d]=dict(n=n,after_correct=ca,before_correct=cb,accuracy_gain=(ca-cb)/n,after_nll=na,before_nll=nb,gain_at_least2pp=ca>=cb+math.ceil(gain*n),nll_not_worse=na<=nb)
 return out

def train_run(model,records,tensors,full,main,lengths,seed,arm,expected=None,callback=None):
 assert len(main)==len(lengths)==STEPS;torch.set_num_threads(4);opt=torch.optim.AdamW(model.parameters(),lr=.0001);trace=dict(losses=[],input_tokens=[],rng_sha256=[])
 for step,(ids,new) in enumerate(zip(main,lengths)):
  # Same starting RNG each step. Token totals also match, not a claim of identical masks at different positions.
  torch.manual_seed(seed+351000+step);model.train();opt.zero_grad(set_to_none=True)
  requested=[records[i]['metadata']['requested_length'] for i in ids] if arm=='six' else new;features=crop(tensors,[full[i] for i in ids],requested);h,pitch=logits(model,features,list(range(len(ids))));y=tensors['y'][ids];_,d,w,interval=model.heads(h,y[:,0],y[:,1]);ce=torch.nn.functional.cross_entropy;value=ce(pitch,y[:,0])+.25*(ce(d,y[:,1])+ce(w,y[:,2])+ce(interval,y[:,3]))
  value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
  for k,z in [('losses',float(value.detach())),('input_tokens',int(features['lengths'].sum())),('rng_sha256',hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest())]:
   trace[k].append(z)
   if expected is not None:assert z==expected[k][step],(step,k)
  if callback and (step+1)%100==0:callback(model,opt,step+1,trace)
 return opt,trace

def gates(source,native,F5,curve,base,baseline_curve):
 fail=oldtrial.gates(source,native,F5,base)
 comparison=curve_comparison(curve,baseline_curve)
 for d,r in comparison.items():
  if not r['gain_at_least2pp']:fail.append(d+'/sparseDEV/gain_below2pp_vs_initial')
  if not r['nll_not_worse']:fail.append(d+'/sparseDEV/NLL_vs_initial')
 return fail

def main():
 records,vocab,tensors,old_count,*_=e.setup();A.mkdir(exist_ok=True);C.mkdir(exist_ok=True);full=full_indices(records);pre=json.loads((R/'authentic-lengths-v350-preparation.json').read_text());pp=json.loads((R/'authentic-lengths-v350-protocol.json').read_text());assert pre['protocol_sha256']==p.sha(R/'authentic-lengths-v350-protocol.json');assert pp['implementation_sha256']==p.sha(ROOT/'scripts/prepare-lengths-v350.py') and pp['helper_sha256']==p.sha(ROOT/'training/authentic_lengths_v350.py');draws=json.loads((R/'solo-expansion-v340-draws.json').read_text());assert pp['draws_sha256']==p.sha(R/'solo-expansion-v340-draws.json');oldpre=json.loads((R/'feedback-v347-preparation.json').read_text())
 protocol=dict(date='2026-11-27',seeds=[17,29],arms=['six','broad'],updates_each=STEPS,lr=.0001,preparation_sha256=p.sha(R/'authentic-lengths-v350-preparation.json'),implementation_sha256=p.sha(Path(__file__)),helper_sha256=pp['helper_sha256'],legacy_gate_sha256=p.sha(ROOT/'scripts/train-feedback-v348.py'),baseline_report_sha256=p.sha(R/'feedback-v347-preparation.json'),frozen_before_candidate_training=True,
  design='Same v338initials, same first600expandedv340sourcepositions/true targets72each, no extra loss/teacher/self-feedback. Only first48 authentic context lengths change; final24rehearsal untouched. Every batch has exactly equal actual note-token total across arms. New length policy covers1..16 after clipping/budgetadjustment, not uniform. Fresh AdamW1e-4; seed+351000+step resets per-step RNG, RNGhashes reported. Equal tokens/updates/targets, not identical ordered dropout masks or kernel-time guarantee.',
  gates='Retain v348 baseline source/native gates, TRAIN exits>=70%/continues>=90%, F5generatedSame8=0bothpolicies/notworsevisible. Also aggregate old/new DEV requested5,6,7,9..15 correctgain>=2pp andNLLnotworse versus initial AND matchedcontrol, both seeds. Curves use authentic views of reusedDEVpositions, not freshworks. No automatic promotion/Mac/listening/commercialclaim.',installed=False)
 e.c.t.b.t.role.freeze(R/'authentic-lengths-v351-protocol.json',protocol);ph=p.sha(R/'authentic-lengths-v351-protocol.json');np=json.loads((R/'macro-native-v325-protocol.json').read_text());cases=np['cases'];names=set(np['greedy_unique_case_names']);unique=[x for x in cases if x['name'] in names];results=[]
 for seed in (17,29):
  prep=pre['seeds'][str(seed)];base=oldpre['seeds'][str(seed)];assert prep['reference_baseline_report_sha256']==p.sha(R/'feedback-v347-preparation.json');init=p.C/f'seed{seed}-initial.safetensors';assert p.sha(init)==prep['initial_sha256']==base['initial_sha256'];path=p.A/prep['lengths_archive'];assert p.sha(path)==prep['lengths_sha256'];lengths=json.loads(gzip.decompress(path.read_bytes()));mainb=[x['expanded'] for x in draws[str(seed)][:STEPS]]
  for arm in ('six','broad'):
   label=f'{arm}-{seed}';rp=R/f'authentic-lengths-v351-{label}.json'
   if rp.exists():
    r=json.loads(rp.read_text());assert r['protocol_sha256']==ph;results.append(r);continue
   model=t.make(vocab,load_file(str(init)))
   def save(m,opt,step,trace):
    save_file({k:v.contiguous() for k,v in m.state_dict().items()},str(C/f'{label}-{step}.safetensors'));torch.save(dict(optimizer=opt.state_dict(),rng=torch.get_rng_state(),step=step,**trace),C/f'{label}-{step}-optimizer.pt');print('TRAIN',label,step,trace['losses'][-1],flush=True)
   opt,trace=train_run(model,records,tensors,full,mainb,lengths,seed,arm,callback=save);source=e.source_scores(model,records,tensors,old_count);cohort=oldtrial.cohorts(model,records,tensors);curve=p.curve(model,records,tensors,full);native=e.native(model,vocab,cases,unique,A/f'{label}-native.json.gz');F5=t.f5_native(model,vocab,A/f'{label}-F5.json.gz');fail=gates(source,native,F5,curve,base,prep['baseline_curve']);w=C/f'{label}-{STEPS}.safetensors';o=C/f'{label}-{STEPS}-optimizer.pt';backup=A/f'{label}-initial-model-optimizer.tar.gz'
   with tarfile.open(backup,'w:gz') as tf:tf.add(init,arcname='initial.safetensors');tf.add(w,arcname='model.safetensors');tf.add(o,arcname='optimizer.pt')
   r=dict(label=label,seed=seed,arm=arm,updates=STEPS,protocol_sha256=ph,**trace,source=source,repeat_confusion=cohort,length_curve=curve,native=native,F5=F5,failures=fail,passes_local_gates=not fail,archive=backup.name,archive_sha256=p.sha(backup),initial_sha256=p.sha(init),weights_sha256=p.sha(w),optimizer_sha256=p.sha(o),independent_replay_pending=True,installed=False);p.write(rp,r);results.append(r);print('DONE',label,'SPARSE',curve_comparison(curve,prep['baseline_curve']),'F5',F5['summaries'],'FAIL',fail,flush=True)
 comparisons=[]
 for seed in (17,29):
  a=next(x for x in results if x['seed']==seed and x['arm']=='six');b=next(x for x in results if x['seed']==seed and x['arm']=='broad');assert a['input_tokens']==b['input_tokens'];comparisons.append(dict(seed=seed,broad_vs_six=e.compare(b['source'],b['native'],a['source'],a['native']),sparse_curve_broad_vs_six=curve_comparison(b['length_curve'],a['length_curve']),all_per_step_rng_end_states_equal=a['rng_sha256']==b['rng_sha256']))
 p.write(R/'authentic-lengths-v351-training.json',dict(complete=True,actual_candidate_updates=2400,independent_replay_pending=True,results=[dict(label=x['label'],report=f"authentic-lengths-v351-{x['label']}.json") for x in results],comparisons=comparisons,installed=False,musicality_verified=False))
if __name__=='__main__':main()
