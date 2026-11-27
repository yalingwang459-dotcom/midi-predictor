"""Real repeat-exit/continuation trajectory coverage versus compute-matched zero-loss control."""
import gzip,hashlib,importlib.util,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def module(name,file):
 sp=importlib.util.spec_from_file_location(name,ROOT/file);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
b=module('trajectory367','scripts/train-trajectory-preference-v367.py');p=b.p
from training.forecast_fusion_v363 import make
from training.future_phrase_v361 import HORIZONS
from training.authentic_lengths_v350 import crop
paths=b.paths;scores=b.scores;R=b.R;sha=b.sha;write=b.write;A=ROOT/'training/research-archives/repeat-coverage-v372';C=Path('/workspace/pretrained-model-cache/repeat-coverage-v372');STEPS=400

def coverage_views(rows):
 out=[];features=[]
 for row in rows:
  for length in row['allowed_lengths']:
   pair=dict(prefix=row['input'][-length:],positive=row['positive'],negative=row['positive']);features.append({k:v[:24] for k,v in paths(pair).items()});out.append(dict(source_position=row['source_position'],group=row['group'],kind=row['kind'],length=length))
 return out,features

def coverage_draws(views,seed):
 g=torch.Generator().manual_seed(seed+372000);exits=sorted({x['group'] for x in views if x['kind']=='repeat_exit'});pools={('repeat_exit',group):[j for j,x in enumerate(views) if x['kind']=='repeat_exit' and x['group']==group] for group in exits};pools[('repeat_continue','all')]=[j for j,x in enumerate(views) if x['kind']=='repeat_continue'];queues={key:[] for key in pools};out=[]
 for step in range(400):
  key=('repeat_continue','all') if step%2==0 else ('repeat_exit',exits[(step//2)%len(exits)])
  if not queues[key]:queues[key]=[pools[key][i] for i in torch.randperm(len(pools[key]),generator=g).tolist()]
  out.append(queues[key].pop())
 return out

def coverage_loss(model,f):
 h=model.encode(**{k:f[k] for k in ('pitch','interval','numeric','lengths','progress')});last=f['pitch'][torch.arange(24),f['lengths']-1];return torch.nn.functional.cross_entropy(model.pitch_logits(h,last),f['target'])

def train_run(model,tensors,old_count,d,rows,features,reference,seed,arm,coverage,expected=None,callback=None):
 torch.set_num_threads(4);core=[x for name,x in model.named_parameters() if not name.startswith('future_pitch.')];opt=torch.optim.AdamW([dict(params=core,weight_decay=.01),dict(params=list(model.future_pitch.parameters()),weight_decay=0.)],lr=.0001);trace={k:[] for k in ('losses','base_losses','extra_losses','current_losses','future_losses','positive_losses','preference_losses','coverage_losses','relative_margins','input_tokens','rng_sha256')};ce=torch.nn.functional.cross_entropy
 for step,(ids,ex,q,j,ci) in enumerate(zip(d['main'],d['extra'],d['queries'],d['pairs'],d['coverage'])):
  torch.manual_seed(seed+372000+step);model.train();opt.zero_grad(set_to_none=True);f={k:tensors[k][ids] for k in ('pitch','interval','numeric','lengths')};base=p.p.n.p.prior.objective(model,f,tensors['y'][ids]);xf=crop(tensors,ex['ids'],ex['lengths']);xl=p.p.n.p.prior.objective(model,xf,tensors['y'][ex['ids']]);ri=[old_count+rows[i]['source_position']*6+5 for i in q['rows']];qf=crop(tensors,ri,q['lengths']);hb=model.encode_base(**qf);last=qf['pitch'][torch.arange(5),qf['lengths']-1];h=model.fuse(hb,last);y=tensors['y'][ri];pitch=model.pitch_logits(h,last);_,duration,wait,interval=model.heads(h,y[:,0],y[:,1]);current=ce(pitch,y[:,0])+.25*(ce(duration,y[:,1])+ce(wait,y[:,2])+ce(interval,y[:,3]));targets=torch.tensor([[rows[i]['future'][k-1]['pitch'] for k in HORIZONS] for i in q['rows']]);future=torch.stack([ce(z,targets[:,k]) for k,z in enumerate(model.future_logits(hb,last))]).mean()
  model.eval();s=scores(model,features[j]);positive=-s[0]/24;relative=((s[0]-s[1])-(reference[j][0]-reference[j][1]))/24;preference=torch.nn.functional.softplus(-relative);cl=coverage_loss(model,coverage[ci]);value=base+.25*(xl+current+future)+.1*positive+.5*preference+(0.1 if arm=='coverage' else 0.)*cl;value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
  values=dict(losses=float(value.detach()),base_losses=float(base.detach()),extra_losses=float(xl.detach()),current_losses=float(current.detach()),future_losses=float(future.detach()),positive_losses=float(positive.detach()),preference_losses=float(preference.detach()),coverage_losses=float(cl.detach()),relative_margins=float(relative.detach()),input_tokens=int(f['lengths'].sum()+xf['lengths'].sum()+qf['lengths'].sum()+features[j]['lengths'].sum()+coverage[ci]['lengths'].sum()),rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest())
  for k,z in values.items():
   trace[k].append(z)
   if expected is not None:assert z==expected[k][step],(step,k,z,expected[k][step])
  if callback and (step+1)%100==0:callback(model,opt,step+1,trace)
 return opt,trace

def main():
 assert json.loads((R/'repeat-trajectories-v371-verification.json').read_text())['complete'];records,vocab,tensors,old_count,*_=p.e.setup();A.mkdir(exist_ok=True);C.mkdir(exist_ok=True);pairpath=ROOT/'training/research-archives/shared-pairs-v366/pairs.json.gz';oldproto=json.loads((R/'trajectory-preference-v367-protocol.json').read_text());assert sha(pairpath)==oldproto['pair_sha256'];pairs=json.loads(gzip.decompress(pairpath.read_bytes()));features=[paths(x) for x in pairs];cp=ROOT/'training/research-archives/repeat-trajectories-v371/rows.json.gz';cprep=json.loads((R/'repeat-trajectories-v371-preparation.json').read_text());assert sha(cp)==cprep['sha256'];corpus=json.loads(gzip.decompress(cp.read_bytes()));views,coverage=coverage_views(corpus);prep=json.loads((R/'real-future-v361-preparation.json').read_text());path=p.p.chain.A/prep['rows_archive'];assert sha(path)==prep['rows_sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));original=json.loads((R/'solo-expansion-v340-draws.json').read_text());draws={str(seed):dict(main=[x['expanded'] for x in original[str(seed)][696:1096]],extra=p.p.n.p.prior.p.extra_draws(records,tensors,seed+24000)[:400],queries=p.p.future_draws(rows,seed+16000)[:400],pairs=b.pair_draws(pairs,seed+8000),coverage=coverage_draws(views,seed)) for seed in (17,29)};dp=A/'draws.json.gz';dp.write_bytes(gzip.compress(json.dumps(draws,separators=(',',':')).encode(),mtime=0));vp=A/'views.json.gz';vp.write_bytes(gzip.compress(json.dumps(views,separators=(',',':')).encode(),mtime=0));protocol=dict(date='2026-11-27',implementation_sha256=sha(Path(__file__)),prior_implementation_sha256=sha(ROOT/'scripts/train-trajectory-preference-v367.py'),coverage_verification_sha256=sha(R/'repeat-trajectories-v371-verification.json'),coverage_data_sha256=sha(cp),views_sha256=sha(vp),pair_sha256=sha(pairpath),draws_sha256=sha(dp),parents={str(seed):sha(R/f'trajectory-preference-v367-preference-{seed}.json') for seed in (17,29)},seeds=[17,29],arms=['control','coverage'],updates_each=400,total_candidate_budget=1600,frozen_before_training=True,design='Both same367preferenceparents, notselected369models. Bothretainoriginal72+18+5main/current/futurelosses andold77positiveCE.1/preference.5withownfixedparentreferences. Bothcompute24additionalcausalpitchqueriesfromverified377realrepeatprefixsourcepositions/1458authenticviews. ExtraCEcoefficient0controlvs.1coverageonlychange. Drawhalfactualcontinue/halfactualexit; exitgroupsroundrobinfive, continueonlyavailableKoppraschcollection; realpriorlength2/4/8/16viewsuniformshuffledwithinkind/group. No filteringpositivefuturesforrepetition, no negativelabel/newpitch, no testprimerinput. OnepersistentAdamW400steps, samedraws/dropoutRNG/tokens, sameextra24forwardbotharms. Sourcecoverageintervention,notsamequerybankrefresh. No inferencecap/repair/sourcecopying, noStudio.',gates='PriorTRAIN70/90,source/NLL/genuinerepeatretention,F5same8zero,ordinarysame24zero,all55exact64same24zero,AB8nonregression; matchedcontrolandlistening/Mac/blindchecks stillneeded.',installed=False);p.e.c.t.b.t.role.freeze(R/'repeat-coverage-v372-protocol.json',protocol);ph=sha(R/'repeat-coverage-v372-protocol.json');np=json.loads((R/'macro-native-v325-protocol.json').read_text());cases=np['cases'];unique=[x for x in cases if x['name'] in set(np['greedy_unique_case_names'])];full=p.p.n.p.prior.p.previous.full_indices(records);results=[]
 for seed in (17,29):
  pr=json.loads((R/f'trajectory-preference-v367-preference-{seed}.json').read_text());path=b.A/pr['archive'];assert sha(path)==pr['archive_sha256']
  with tarfile.open(path) as tf:state=load(tf.extractfile('model.safetensors').read())
  initial=C/f'{seed}-initial.safetensors';save_file({k:v.contiguous() for k,v in state.items()},str(initial));parent=make(vocab,state,seed,'forecast');parent.eval();torch.set_num_threads(4)
  with torch.inference_mode():reference=[scores(parent,f).clone() for f in features]
  refpath=A/f'reference-{seed}.json';write(refpath,[x.tolist() for x in reference])
  for arm in ('control','coverage'):
   label=f'{arm}-{seed}';rp=R/f'repeat-coverage-v372-{label}.json'
   if rp.exists():
    r=json.loads(rp.read_text());assert r['protocol_sha256']==ph;results.append(r);continue
   model=make(vocab,state,seed,'forecast')
   def save(m,opt,step,trace):
    save_file({k:v.contiguous() for k,v in m.state_dict().items()},str(C/f'{label}-{step}.safetensors'));torch.save(dict(optimizer=opt.state_dict(),rng=torch.get_rng_state(),step=step,**trace),C/f'{label}-{step}-optimizer.pt');print('TRAIN',label,step,trace['losses'][-1],trace['coverage_losses'][-1],flush=True)
   opt,trace=train_run(model,tensors,old_count,draws[str(seed)],rows,features,reference,seed,arm,coverage,callback=save);source=p.e.source_scores(model,records,tensors,old_count);cohort=p.p.n.p.prior.p.previous.oldtrial.cohorts(model,records,tensors);curve=p.p.n.p.prior.p.p.curve(model,records,tensors,full);ni=p.p.n.native(model,vocab,cases,unique,A/f'{label}-native.json.gz');fi=p.p.n.F5(model,vocab,A/f'{label}-F5.json.gz');extended=p.p.exact64(model,vocab,unique,A/f'{label}-exact64.json.gz');p.A=A;mx=p.maximum(ni);fail=p.p.n.gates(source,ni,fi,curve,dict(cases24=extended['cases24']),pr,mx)
   if extended['AB8']>pr['exact64']['AB8']:fail.append('exact64/AB8_regression')
   w=C/f'{label}-400.safetensors';o=C/f'{label}-400-optimizer.pt';backup=A/f'{label}-initial-model-optimizer.tar.gz'
   with tarfile.open(backup,'w:gz') as tf:tf.add(initial,arcname='initial.safetensors');tf.add(w,arcname='model.safetensors');tf.add(o,arcname='optimizer.pt')
   r=dict(label=label,seed=seed,arm=arm,updates=400,protocol_sha256=ph,reference_sha256=sha(refpath),**trace,source=source,repeat_confusion=cohort,length_curve=curve,native=ni,F5=fi,exact64=extended,max_generated_same=mx,failures=fail,passes_local_gates=not fail,archive=backup.name,archive_sha256=sha(backup),initial_sha256=sha(initial),weights_sha256=sha(w),optimizer_sha256=sha(o),independent_replay_pending=True,installed=False);write(rp,r);results.append(r);print('DONE',label,'MAX',mx,'64',extended,'FAIL',fail,flush=True)
 comparisons=[]
 for seed in (17,29):
  a=next(x for x in results if x['seed']==seed and x['arm']=='coverage');c=next(x for x in results if x['seed']==seed and x['arm']=='control');comparisons.append(dict(seed=seed,coverage_vs_control=p.e.compare(a['source'],a['native'],c['source'],c['native']),identical_token_traces=a['input_tokens']==c['input_tokens'],identical_rng_traces=a['rng_sha256']==c['rng_sha256']))
 write(R/'repeat-coverage-v372-training.json',dict(complete=True,actual_candidate_updates=1600,results=[dict(label=x['label'],report=f"repeat-coverage-v372-{x['label']}.json") for x in results],comparisons=comparisons,independent_replay_pending=True,installed=False,musicality_verified=False))
if __name__=='__main__':main()
