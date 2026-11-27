"""Matched real-trajectory imitation controls and frozen-reference pitch preference trial."""
import collections,gzip,hashlib,importlib.util,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('prior363',ROOT/'scripts/train-forecast-fusion-v363.py');p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
from training.forecast_fusion_v363 import make
from training.macro_note_model_v324 import note_arrays
from training.observed_progress_v357 import history_progress
from training.future_phrase_v361 import HORIZONS
from training.authentic_lengths_v350 import crop
R=p.R;A=ROOT/'training/research-archives/trajectory-preference-v367';C=Path('/workspace/pretrained-model-cache/trajectory-preference-v367');sha=p.sha;write=p.write;STEPS=400

def paths(pair):
 out=[]
 for side in ('positive','negative'):
  history=list(pair['prefix'])
  for target in pair[side]:
   a=note_arrays(history);out.append((*a,history_progress(history)[0],target['pitch']));history.append(target)
 return {k:torch.stack([torch.as_tensor(x[j]) for x in out]) for j,k in enumerate(('pitch','interval','numeric','lengths','progress','target'))}

def scores(model,f):
 h=model.encode(**{k:f[k] for k in ('pitch','interval','numeric','lengths','progress')});last=f['pitch'][torch.arange(48),f['lengths']-1];z=model.pitch_logits(h,last).log_softmax(-1);return z.gather(1,f['target'][:,None]).reshape(2,24).sum(1)

def pair_draws(pairs,seed):
 g=torch.Generator().manual_seed(seed+367000);groups=sorted({r['group'] for r in pairs});pools={k:[j for j,r in enumerate(pairs) if r['group']==k] for k in groups};queues={k:[] for k in groups};out=[]
 for step in range(STEPS):
  k=groups[step%5]
  if not queues[k]:queues[k]=[pools[k][i] for i in torch.randperm(len(pools[k]),generator=g).tolist()]
  out.append(queues[k].pop())
 return out

def train_run(model,tensors,old_count,d,rows,features,reference,seed,arm,expected=None,callback=None):
 torch.set_num_threads(4);core=[x for name,x in model.named_parameters() if not name.startswith('future_pitch.')];opt=torch.optim.AdamW([dict(params=core,weight_decay=.01),dict(params=list(model.future_pitch.parameters()),weight_decay=0.)],lr=.0001);trace={k:[] for k in ('losses','base_losses','extra_losses','current_losses','future_losses','positive_losses','preference_losses','relative_margins','input_tokens','rng_sha256')};ce=torch.nn.functional.cross_entropy
 for step,(ids,ex,q,j) in enumerate(zip(d['main'],d['extra'],d['queries'],d['pairs'])):
  torch.manual_seed(seed+367000+step);model.train();opt.zero_grad(set_to_none=True);f={k:tensors[k][ids] for k in ('pitch','interval','numeric','lengths')};base=p.p.n.p.prior.objective(model,f,tensors['y'][ids]);xf=crop(tensors,ex['ids'],ex['lengths']);xl=p.p.n.p.prior.objective(model,xf,tensors['y'][ex['ids']]);ri=[old_count+rows[i]['source_position']*6+5 for i in q['rows']];qf=crop(tensors,ri,q['lengths']);hb=model.encode_base(**qf);last=qf['pitch'][torch.arange(5),qf['lengths']-1];h=model.fuse(hb,last);y=tensors['y'][ri];pitch=model.pitch_logits(h,last);_,duration,wait,interval=model.heads(h,y[:,0],y[:,1]);current=ce(pitch,y[:,0])+.25*(ce(duration,y[:,1])+ce(wait,y[:,2])+ce(interval,y[:,3]));targets=torch.tensor([[rows[i]['future'][k-1]['pitch'] for k in HORIZONS] for i in q['rows']]);future=torch.stack([ce(z,targets[:,k]) for k,z in enumerate(model.future_logits(hb,last))]).mean()
  model.eval();s=scores(model,features[j]);positive=-s[0]/24;relative=((s[0]-s[1])-(reference[j][0]-reference[j][1]))/24;preference=torch.nn.functional.softplus(-relative);value=base+.25*(xl+current+future)+.1*positive+(0.5 if arm=='preference' else 0.)*preference;value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
  values=dict(losses=float(value.detach()),base_losses=float(base.detach()),extra_losses=float(xl.detach()),current_losses=float(current.detach()),future_losses=float(future.detach()),positive_losses=float(positive.detach()),preference_losses=float(preference.detach()),relative_margins=float(relative.detach()),input_tokens=int(f['lengths'].sum()+xf['lengths'].sum()+qf['lengths'].sum()+features[j]['lengths'].sum()),rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest())
  for k,z in values.items():
   trace[k].append(z)
   if expected is not None:assert z==expected[k][step],(step,k,z,expected[k][step])
  if callback and (step+1)%100==0:callback(model,opt,step+1,trace)
 return opt,trace

def main():
 torch.set_num_threads(4);assert json.loads((R/'shared-pairs-v366-verification.json').read_text())['complete'];records,vocab,tensors,old_count,*_=p.e.setup();A.mkdir(exist_ok=True);C.mkdir(exist_ok=True);prep=json.loads((R/'shared-pairs-v366-preparation.json').read_text());pairpath=ROOT/'training/research-archives/shared-pairs-v366'/prep['archive'];assert sha(pairpath)==prep['sha256'] and prep['passes_coverage'];pairs=json.loads(gzip.decompress(pairpath.read_bytes()));features=[paths(x) for x in pairs];futureprep=json.loads((R/'real-future-v361-preparation.json').read_text());rows=json.loads(gzip.decompress((p.p.chain.A/futureprep['rows_archive']).read_bytes()));original=json.loads((R/'solo-expansion-v340-draws.json').read_text());draws={}
 for seed in (17,29):
  stream=original[str(seed)][1048:]+original[str(seed)][:296];draws[str(seed)]=dict(main=[x['expanded'] for x in stream],extra=p.p.n.p.prior.p.extra_draws(records,tensors,seed+16000)[:STEPS],queries=p.p.future_draws(rows,seed+8000)[:STEPS],pairs=pair_draws(pairs,seed))
 path=A/'draws.json.gz';path.write_bytes(gzip.compress(json.dumps(draws,separators=(',',':')).encode(),mtime=0));protocol=dict(date='2026-11-27',implementation_sha256=sha(Path(__file__)),parents={str(s):sha(R/f'forecast-fusion-v363-forecast-{s}.json') for s in (17,29)},pair_sha256=sha(pairpath),pair_verification_sha256=sha(R/'shared-pairs-v366-verification.json'),draws_sha256=sha(path),seeds=[17,29],arms=['imitation','preference'],updates_each=STEPS,total_candidate_updates=1600,frozen_before_training=True,design='Both arms same existing forecast architecture, main72+extra18+5source queries and future auxiliary.25. Both add .1 mean real-positive24 pitch CE. Treatment adds .5 softplus(-((sumpos-sumneg)-(ownfrozenparent sumpos-sumneg))/24). Shared77 offpolicy actual model negatives, references ownseed. No fabricatednegative labels. All24 contexts causal; last16 plus fullobserved branch progress; pitch-only path loss avoids augmented timing-vocabulary OOV. Trajectory forwards eval with gradient, ordinary forwards train. Identical batches dropout seeds tokencounts and optimizer. Weak corpus preference not human musicality. Fixed400steps no earlyselection or refreshing.',gates='Prior TRAIN70/90,source retention,F5same8zero,ordinarysame24zero,all55exact64same24zero,AB8nonregression. Also matchedcontrol comparisons required before efficacy. No inference repair/retrieval/cap; no Studio update.',installed=False);p.e.c.t.b.t.role.freeze(R/'trajectory-preference-v367-protocol.json',protocol);ph=sha(R/'trajectory-preference-v367-protocol.json');np=json.loads((R/'macro-native-v325-protocol.json').read_text());cases=np['cases'];unique=[x for x in cases if x['name'] in set(np['greedy_unique_case_names'])];full=p.p.n.p.prior.p.previous.full_indices(records);results=[]
 for seed in (17,29):
  parent=json.loads((R/f'forecast-fusion-v363-forecast-{seed}.json').read_text());archive=p.A/parent['archive'];assert sha(archive)==parent['archive_sha256']
  with tarfile.open(archive) as tf:state=load(tf.extractfile('model.safetensors').read())
  model=make(vocab,state,seed,'forecast');model.eval()
  with torch.inference_mode():reference=[scores(model,f).clone() for f in features]
  refpath=A/f'reference-{seed}.json';write(refpath,[x.tolist() for x in reference]);initial=C/f'{seed}-initial.safetensors';save_file({k:v.contiguous() for k,v in state.items()},str(initial))
  for arm in ('imitation','preference'):
   label=f'{arm}-{seed}';rp=R/f'trajectory-preference-v367-{label}.json'
   if rp.exists():results.append(json.loads(rp.read_text()));continue
   model=make(vocab,state,seed,'forecast')
   def save(m,opt,step,trace):
    save_file({k:v.contiguous() for k,v in m.state_dict().items()},str(C/f'{label}-{step}.safetensors'));torch.save(dict(optimizer=opt.state_dict(),rng=torch.get_rng_state(),step=step,**trace),C/f'{label}-{step}-optimizer.pt');print('TRAIN',label,step,trace['losses'][-1],trace['relative_margins'][-1],flush=True)
   opt,trace=train_run(model,tensors,old_count,draws[str(seed)],rows,features,reference,seed,arm,callback=save);source=p.e.source_scores(model,records,tensors,old_count);cohort=p.p.n.p.prior.p.previous.oldtrial.cohorts(model,records,tensors);curve=p.p.n.p.prior.p.p.curve(model,records,tensors,full);ni=p.p.n.native(model,vocab,cases,unique,A/f'{label}-native.json.gz');fi=p.p.n.F5(model,vocab,A/f'{label}-F5.json.gz');extended=p.p.exact64(model,vocab,unique,A/f'{label}-exact64.json.gz');p.A=A;mx=p.maximum(ni);fail=p.p.n.gates(source,ni,fi,curve,dict(cases24=extended['cases24']),parent,mx)
   if extended['AB8']>parent['exact64']['AB8']:fail.append('exact64/AB8_regression')
   w=C/f'{label}-400.safetensors';o=C/f'{label}-400-optimizer.pt';backup=A/f'{label}-initial-model-optimizer.tar.gz'
   with tarfile.open(backup,'w:gz') as tf:tf.add(initial,arcname='initial.safetensors');tf.add(w,arcname='model.safetensors');tf.add(o,arcname='optimizer.pt')
   model.eval()
   with torch.inference_mode():finalscores=[scores(model,f) for f in features]
   margins=[float(((s[0]-s[1])-(r[0]-r[1]))/24) for s,r in zip(finalscores,reference)];r=dict(label=label,seed=seed,arm=arm,updates=STEPS,protocol_sha256=ph,reference_sha256=sha(refpath),**trace,source=source,repeat_confusion=cohort,length_curve=curve,native=ni,F5=fi,exact64=extended,max_generated_same=mx,mean_TRAIN_relative_margin=sum(margins)/len(margins),positive_TRAIN_pitch_nll=sum(float(-s[0]/24) for s in finalscores)/len(finalscores),failures=fail,passes_local_gates=not fail,archive=backup.name,archive_sha256=sha(backup),initial_sha256=sha(initial),weights_sha256=sha(w),optimizer_sha256=sha(o),independent_replay_pending=True,installed=False);write(rp,r);results.append(r);print('DONE',label,'MAX',mx,'64',extended,'FAIL',fail,flush=True)
  p.A=ROOT/'training/research-archives/forecast-fusion-v363'
 comparisons=[]
 for seed in (17,29):
  a=next(x for x in results if x['seed']==seed and x['arm']=='preference');b=next(x for x in results if x['seed']==seed and x['arm']=='imitation');comparisons.append(dict(seed=seed,preference_vs_imitation=p.e.compare(a['source'],a['native'],b['source'],b['native']),identical_token_traces=a['input_tokens']==b['input_tokens'],identical_rng_traces=a['rng_sha256']==b['rng_sha256']))
 write(R/'trajectory-preference-v367-training.json',dict(complete=True,actual_candidate_updates=1600,results=[dict(label=x['label'],report=f"trajectory-preference-v367-{x['label']}.json") for x in results],comparisons=comparisons,independent_replay_pending=True,installed=False,musicality_verified=False))
if __name__=='__main__':main()
