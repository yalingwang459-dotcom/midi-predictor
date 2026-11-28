"""Matched extra readout capacity: genuine earlier states versus final-state control."""
import gzip,hashlib,importlib.util,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('runtime383',ROOT/'scripts/window-history-runtime-v383.py');rt=importlib.util.module_from_spec(sp);sp.loader.exec_module(rt)
base=rt.base;p=base.p;b=base.b;R=base.R;sha=base.sha;write=base.write;paths=base.paths;scores=base.scores
from training.early_readout_v386 import make
from training.history_window_v383 import source_features
from training.future_phrase_v361 import HORIZONS
from training.authentic_lengths_v350 import crop
from training.direct_anchor_v374 import initial_views,oracle,fit
A=ROOT/'training/research-archives/early-readout-v386';C=Path('/workspace/pretrained-model-cache/early-readout-v386');STEPS=400
PARENT=ROOT/'training/research-archives/history-window-v383'

def coverage_loss(model,f):
 h=model.encode(**{k:f[k] for k in ('pitch','interval','numeric','lengths','progress')});last=f['pitch'][torch.arange(len(h)),f['lengths']-1];return torch.nn.functional.cross_entropy(model.pitch_logits(h,last),f['target'])

def train_run(model,tensors,old_count,d,rows,features,reference,seed,arm,coverage,expected=None,callback=None):
 torch.set_num_threads(4);core=[x for name,x in model.named_parameters() if not name.startswith('future_pitch.')];opt=torch.optim.AdamW([dict(params=core,weight_decay=.01),dict(params=list(model.future_pitch.parameters()),weight_decay=0.)],lr=.0001);trace={k:[] for k in ('losses','base_losses','extra_losses','current_losses','future_losses','positive_losses','preference_losses','coverage_losses','relative_margins','input_tokens','rng_sha256')};ce=torch.nn.functional.cross_entropy
 for step,(ids,ex,q,j,ci) in enumerate(zip(d['main'],d['extra'],d['queries'],d['pairs'],d['coverage'])):
  torch.manual_seed(seed+386000+step);model.train();opt.zero_grad(set_to_none=True);f={k:tensors[k][ids] for k in ('pitch','interval','numeric','lengths')};base=p.p.n.p.prior.objective(model,f,tensors['y'][ids]);xf=crop(tensors,ex['ids'],ex['lengths']);xl=p.p.n.p.prior.objective(model,xf,tensors['y'][ex['ids']]);ri=[old_count+rows[i]['source_position']*6+5 for i in q['rows']];qf=crop(tensors,ri,q['lengths']);hb=model.encode_base(**qf);last=qf['pitch'][torch.arange(5),qf['lengths']-1];h=model.fuse(hb,last);y=tensors['y'][ri];pitch=model.pitch_logits(h,last);_,duration,wait,interval=model.heads(h,y[:,0],y[:,1]);current=ce(pitch,y[:,0])+.25*(ce(duration,y[:,1])+ce(wait,y[:,2])+ce(interval,y[:,3]));targets=torch.tensor([[rows[i]['future'][k-1]['pitch'] for k in HORIZONS] for i in q['rows']]);future=torch.stack([ce(z,targets[:,k]) for k,z in enumerate(model.future_logits(hb,last))]).mean()
  model.eval();s=scores(model,features[j]);positive=-s[0]/24;relative=((s[0]-s[1])-(reference[j][0]-reference[j][1]))/24;preference=torch.nn.functional.softplus(-relative);cl=coverage_loss(model,{k:x[ci] for k,x in coverage.items()});value=base+.25*(xl+current+future)+.1*positive+.5*preference+cl;value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
  values=dict(losses=float(value.detach()),base_losses=float(base.detach()),extra_losses=float(xl.detach()),current_losses=float(current.detach()),future_losses=float(future.detach()),positive_losses=float(positive.detach()),preference_losses=float(preference.detach()),coverage_losses=float(cl.detach()),relative_margins=float(relative.detach()),input_tokens=int(f['lengths'].sum()+xf['lengths'].sum()+qf['lengths'].sum()+features[j]['lengths'].sum()+coverage['lengths'][ci].sum()),rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest())
  for k,z in values.items():
   trace[k].append(z)
   if expected is not None:assert z==expected[k][step],(step,k,z,expected[k][step])
  if callback and (step+1)%100==0:callback(model,opt,step+1,trace)
 return opt,trace

def main():
 assert json.loads((R/'early-readout-v386-preflight.json').read_text())['complete'] and json.loads((R/'long-history-v382-verification.json').read_text())['complete'];records,vocab,tensors,old_count,*_=p.e.setup();A.mkdir(exist_ok=True);C.mkdir(exist_ok=True);fp=ROOT/'training/research-archives/long-history-v382/rows.json.gz';prep=json.loads((R/'long-history-v382-preparation.json').read_text());assert sha(fp)==prep['sha256'];corpus=json.loads(gzip.decompress(fp.read_bytes()));bank={window:source_features(corpus,window) for window in (16,64)};old_corpus=[x for x in corpus if isinstance(x['source_position'],int)];new_corpus=[x for x in corpus if not isinstance(x['source_position'],int)];old_views,old_f=initial_views(old_corpus);new_views,new_f=initial_views(new_corpus);_,good=oracle(old_views,old_f);_,new_good=oracle(new_views,new_f);sparse=old_views+new_views;byid={x['source_position']:j for j,x in enumerate(corpus)};pp=ROOT/'training/research-archives/shared-pairs-v366/pairs.json.gz';pairs=json.loads(gzip.decompress(pp.read_bytes()));assert sha(pp)==json.loads((R/'trajectory-preference-v367-protocol.json').read_text())['pair_sha256'];features=[paths(x) for x in pairs];fprep=json.loads((R/'real-future-v361-preparation.json').read_text());rp=p.p.chain.A/fprep['rows_archive'];assert sha(rp)==fprep['rows_sha256'];rows=json.loads(gzip.decompress(rp.read_bytes()));original=json.loads((R/'solo-expansion-v340-draws.json').read_text());draws={}
 for seed in (17,29):
  _,mixed=base.paired_draws(old_views,new_views,seed+7000);draws[str(seed)]=dict(main=[x['expanded'] for x in original[str(seed)][192:592]],extra=p.p.n.p.prior.p.extra_draws(records,tensors,seed+44000)[:400],queries=p.p.future_draws(rows,seed+36000)[:400],pairs=b.pair_draws(pairs,seed+28000)[:400],coverage=[[byid[sparse[j]['source_position']] for j in batch] for batch in mixed[:400]])
 dp=A/'draws.json.gz';dp.write_bytes(gzip.compress(json.dumps(draws,separators=(',',':')).encode(),mtime=0));protocol=dict(date='2026-11-28',implementation_sha256=sha(Path(__file__)),model_helper_sha256=sha(ROOT/'training/early_readout_v386.py'),runtime_helper_sha256=sha(ROOT/'scripts/window-history-runtime-v383.py'),data_sha256=sha(fp),source_verification_sha256=sha(R/'long-history-v382-verification.json'),preflight_sha256=sha(R/'early-readout-v386-preflight.json'),memory_audit_sha256=sha(R/'memory-path-v385-audit.json'),pair_sha256=sha(pp),draws_sha256=sha(dp),parents={str(seed):sha(R/f'history-window-v383-long-{seed}.json') for seed in (17,29)},benchmarks={str(seed):sha(R/f'trajectory-preference-v367-preference-{seed}.json') for seed in (17,29)},arms=['control','memory'],window=64,added_parameters_each=65536,updates_each=400,total_candidate_budget=1600,frozen_before_training=True,design='Same383long parent, same zero-initialized65536-parameter projection in both arms. Control projection reads final GRU hidden; memory reads mean top-layer GRU states older than most recent16, falling back to same final hidden if no older states. Compute pool in both; only projection input differs. Both actual64-note source histories, full past progress, all source targets/objectives/tokens and RNG matched. Sources already admitted TRAIN, no future inputs/cross-segment stitching. Frozen367 acceptance and old33770/90 fit retained; all55timed greedy128 Same8/AB8 zero and no exact input cycle required; retain all source/native/F5/64 gates. No output cap/reroll/substitution/retrieval/Studio.');p.e.c.t.b.t.role.freeze(R/'early-readout-v386-protocol.json',protocol);ph=sha(R/'early-readout-v386-protocol.json');np=json.loads((R/'macro-native-v325-protocol.json').read_text());cases=np['cases'];unique=[x for x in cases if x['name'] in set(np['greedy_unique_case_names'])];full=p.p.n.p.prior.p.previous.full_indices(records);results=[]
 for seed in (17,29):
  parent=json.loads((R/f'history-window-v383-long-{seed}.json').read_text());path=PARENT/parent['archive'];assert sha(path)==parent['archive_sha256'];benchmark=json.loads((R/f'trajectory-preference-v367-preference-{seed}.json').read_text())
  with tarfile.open(path) as tf:state=load(tf.extractfile('model.safetensors').read())
  state={k:v.detach().clone() for k,v in make(vocab,state,seed,'control').state_dict().items()};initial=C/f'{seed}-initial.safetensors';save_file({k:v.contiguous() for k,v in state.items()},str(initial));m=make(vocab,state,seed,'control');m.eval();torch.set_num_threads(4)
  with torch.inference_mode():reference=[scores(m,x).clone() for x in features]
  refpath=A/f'reference-{seed}.json';write(refpath,[x.tolist() for x in reference])
  for arm,window in (('control',64),('memory',64)):
   label=f'{arm}-{seed}';reportpath=R/f'early-readout-v386-{label}.json'
   if reportpath.exists():
    r=json.loads(reportpath.read_text());assert r['protocol_sha256']==ph;results.append(r);continue
   model=make(vocab,state,seed,arm)
   def checkpoint(m,opt,step,trace):
    save_file({k:v.contiguous() for k,v in m.state_dict().items()},str(C/f'{label}-{step}.safetensors'));torch.save(dict(optimizer=opt.state_dict(),rng=torch.get_rng_state(),step=step,**trace),C/f'{label}-{step}-optimizer.pt');print('TRAIN',label,step,trace['losses'][-1],flush=True)
   opt,trace=train_run(model,tensors,old_count,draws[str(seed)],rows,features,reference,seed,arm,bank[window],callback=checkpoint);source=p.e.source_scores(model,records,tensors,old_count);cohort=p.p.n.p.prior.p.previous.oldtrial.cohorts(model,records,tensors);curve=p.p.n.p.prior.p.p.curve(model,records,tensors,full);previous=p.p.n.generate;p.p.n.generate=rt.generate
   try:ni=p.p.n.native(model,vocab,cases,unique,A/f'{label}-native.json.gz');fi=p.p.n.F5(model,vocab,A/f'{label}-F5.json.gz');extended=p.p.exact64(model,vocab,unique,A/f'{label}-exact64.json.gz');deep=rt.extended128(model,vocab,unique,A/f'{label}-exact128.json.gz')
   finally:p.p.n.generate=previous
   p.A=A;mx=p.maximum(ni);torch.set_num_threads(4);af=fit(model,old_f,old_views,good);nf=fit(model,new_f,new_views,new_good);fail=p.p.n.gates(source,ni,fi,curve,dict(cases24=extended['cases24']),benchmark,mx)
   if af['L16/repeat_exit/unambiguous']['exact_pitch']/271<.7:fail.append('anchor_TRAIN/unambiguous_exit70')
   if af['L16/repeat_continue/unambiguous']['exact_pitch']/66<.9:fail.append('anchor_TRAIN/unambiguous_continue90')
   if extended['Same8']>0:fail.append('exact64/greedySame8_nonzero')
   if extended['AB8']>0:fail.append('exact64/greedyAB8_nonzero')
   if extended['AB8']>benchmark['exact64']['AB8']:fail.append('exact64/AB8_regression')
   if deep['Same8']>0:fail.append('exact128/greedySame8_nonzero')
   if deep['AB8']>0:fail.append('exact128/greedyAB8_nonzero')
   if deep['exact_input_cycle_cases']>0:fail.append('exact128/exact_input_cycles')
   wp=C/f'{label}-400.safetensors';op=C/f'{label}-400-optimizer.pt';backup=A/f'{label}-initial-model-optimizer.tar.gz'
   with tarfile.open(backup,'w:gz') as tf:tf.add(initial,arcname='initial.safetensors');tf.add(wp,arcname='model.safetensors');tf.add(op,arcname='optimizer.pt')
   r=dict(label=label,arm=arm,seed=seed,window=window,readout_norm=float(model.memory_readout.weight.detach().norm()),updates=400,protocol_sha256=ph,reference_sha256=sha(refpath),**trace,source=source,repeat_confusion=cohort,length_curve=curve,native=ni,F5=fi,exact64=extended,exact128=deep,max_generated_same=mx,anchor_fit=af,new_source_fit=nf,failures=fail,passes_local_gates=not fail,archive=backup.name,archive_sha256=sha(backup),initial_sha256=sha(initial),weights_sha256=sha(wp),optimizer_sha256=sha(op),independent_replay_pending=True,installed=False);write(reportpath,r);results.append(r);print('DONE',label,'64',extended,'128',{k:v for k,v in deep.items() if k!='cycles'},'FAIL',fail,flush=True)
 comparisons=[]
 for seed in (17,29):
  a=next(x for x in results if x['seed']==seed and x['arm']=='memory');c=next(x for x in results if x['seed']==seed and x['arm']=='control');comparisons.append(dict(seed=seed,memory_vs_control=p.e.compare(a['source'],a['native'],c['source'],c['native']),same_source_targets=True,identical_rng_traces=a['rng_sha256']==c['rng_sha256'],identical_token_traces=a['input_tokens']==c['input_tokens']))
 write(R/'early-readout-v386-training.json',dict(complete=True,actual_candidate_updates=1600,results=[dict(label=x['label'],report=f"early-readout-v386-{x['label']}.json") for x in results],comparisons=comparisons,independent_replay_pending=True,installed=False,musicality_verified=False))
if __name__=='__main__':main()
