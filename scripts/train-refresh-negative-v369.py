"""Fixed versus refreshed source-grounded loop negatives, same objective and persistent optimizer."""
import gzip,hashlib,importlib.util,json,sys,tarfile
from pathlib import Path
from fractions import Fraction as Q
import torch
from safetensors.torch import load,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def module(name,file):
 sp=importlib.util.spec_from_file_location(name,ROOT/file);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
b=module('trajectory367', 'scripts/train-trajectory-preference-v367.py');p=b.p
s=module('source365','scripts/mine-augmented-pairs-v365.py')
from training.forecast_fusion_v363 import make
from training.future_phrase_v361 import HORIZONS
from training.authentic_lengths_v350 import crop
paths=b.paths;scores=b.scores;R=b.R;sha=b.sha;write=b.write;A=ROOT/'training/research-archives/refresh-negative-v369';C=Path('/workspace/pretrained-model-cache/refresh-negative-v369');STEPS=400

def refresh(model,parent,bank,features,reference,vocab,seed,arm,step):
 torch.set_num_threads(1);model.eval();parent.eval();rows=[]
 for j,pair in enumerate(bank):
  trace=p.p.n.generate(model,s.old.case(pair['prefix'],pair['id']),vocab,'greedy',24);flags=s.old.pattern([x['on']['pitch'] for x in trace['pairs']]);bad=flags['same16'] or flags['alternating16'];adopt=arm=='refresh' and bad
  if adopt:
   negative=[dict(pitch=x['on']['pitch'],velocity=x['on']['vel'],duration_quarters=str(Q(str(x['off']['time']))*Q(4,3)),wait_quarters=str(Q(str(x['on']['time']))*Q(4,3))) for x in trace['pairs']];bank[j]=dict(pair,negative=negative,negative_pattern=flags);features[j]=paths(bank[j])
  rows.append(dict(index=j,id=pair['id'],trace=trace,flags=flags,adopted=bool(adopt)))
 torch.set_num_threads(4)
 with torch.inference_mode():
  for j,r in enumerate(rows):
   if r['adopted']:reference[j]=scores(parent,features[j]).clone()
 return dict(step=step,seed=seed,arm=arm,rows=rows)

def train_run(model,tensors,old_count,d,rows,pairs,parent,seed,arm,expected=None,callback=None,expected_events=None):
 features=[paths(x) for x in pairs];parent.eval();torch.set_num_threads(4)
 with torch.inference_mode():reference=[scores(parent,f).clone() for f in features]
 events=[];bank=[dict(x) for x in pairs]
 torch.set_num_threads(4);core=[x for name,x in model.named_parameters() if not name.startswith('future_pitch.')];opt=torch.optim.AdamW([dict(params=core,weight_decay=.01),dict(params=list(model.future_pitch.parameters()),weight_decay=0.)],lr=.0001);trace={k:[] for k in ('losses','base_losses','extra_losses','current_losses','future_losses','positive_losses','preference_losses','relative_margins','input_tokens','rng_sha256')};ce=torch.nn.functional.cross_entropy
 for step,(ids,ex,q,j) in enumerate(zip(d['main'],d['extra'],d['queries'],d['pairs'])):
  if step in (0,200):
   event=refresh(model,parent,bank,features,reference,vocab_for_run,seed,arm,step)
   if expected_events is not None:assert event==expected_events[len(events)],('refresh',seed,arm,step)
   events.append(event);print('REFRESH',seed,arm,step,sum(x['adopted'] for x in event['rows']),flush=True)
  torch.manual_seed(seed+369000+step);model.train();opt.zero_grad(set_to_none=True);f={k:tensors[k][ids] for k in ('pitch','interval','numeric','lengths')};base=p.p.n.p.prior.objective(model,f,tensors['y'][ids]);xf=crop(tensors,ex['ids'],ex['lengths']);xl=p.p.n.p.prior.objective(model,xf,tensors['y'][ex['ids']]);ri=[old_count+rows[i]['source_position']*6+5 for i in q['rows']];qf=crop(tensors,ri,q['lengths']);hb=model.encode_base(**qf);last=qf['pitch'][torch.arange(5),qf['lengths']-1];h=model.fuse(hb,last);y=tensors['y'][ri];pitch=model.pitch_logits(h,last);_,duration,wait,interval=model.heads(h,y[:,0],y[:,1]);current=ce(pitch,y[:,0])+.25*(ce(duration,y[:,1])+ce(wait,y[:,2])+ce(interval,y[:,3]));targets=torch.tensor([[rows[i]['future'][k-1]['pitch'] for k in HORIZONS] for i in q['rows']]);future=torch.stack([ce(z,targets[:,k]) for k,z in enumerate(model.future_logits(hb,last))]).mean()
  model.eval();s=scores(model,features[j]);positive=-s[0]/24;relative=((s[0]-s[1])-(reference[j][0]-reference[j][1]))/24;preference=torch.nn.functional.softplus(-relative);value=base+.25*(xl+current+future)+.1*positive+.5*preference;value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
  values=dict(losses=float(value.detach()),base_losses=float(base.detach()),extra_losses=float(xl.detach()),current_losses=float(current.detach()),future_losses=float(future.detach()),positive_losses=float(positive.detach()),preference_losses=float(preference.detach()),relative_margins=float(relative.detach()),input_tokens=int(f['lengths'].sum()+xf['lengths'].sum()+qf['lengths'].sum()+features[j]['lengths'].sum()),rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest())
  for k,z in values.items():
   trace[k].append(z)
   if expected is not None:assert z==expected[k][step],(step,k,z,expected[k][step])
  if callback and (step+1)%100==0:callback(model,opt,step+1,trace)
 return opt,trace,events

def main():
 global vocab_for_run
 assert json.loads((R/'trajectory-preference-v367-verification.json').read_text())['complete'];records,vocab,tensors,old_count,*_=p.e.setup();vocab_for_run=vocab;A.mkdir(exist_ok=True);C.mkdir(exist_ok=True);pairpath=ROOT/'training/research-archives/shared-pairs-v366/pairs.json.gz';previous=json.loads((R/'trajectory-preference-v367-protocol.json').read_text());assert sha(pairpath)==previous['pair_sha256'];pairs=json.loads(gzip.decompress(pairpath.read_bytes()));prep=json.loads((R/'real-future-v361-preparation.json').read_text());path=p.p.chain.A/prep['rows_archive'];assert sha(path)==prep['rows_sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));original=json.loads((R/'solo-expansion-v340-draws.json').read_text());draws={str(seed):dict(main=[x['expanded'] for x in original[str(seed)][296:696]],extra=p.p.n.p.prior.p.extra_draws(records,tensors,seed+20000)[:400],queries=p.p.future_draws(rows,seed+12000)[:400],pairs=b.pair_draws(pairs,seed+4000)) for seed in (17,29)};dp=A/'draws.json.gz';dp.write_bytes(gzip.compress(json.dumps(draws,separators=(',',':')).encode(),mtime=0));protocol=dict(date='2026-11-27',implementation_sha256=sha(Path(__file__)),prior_implementation_sha256=sha(ROOT/'scripts/train-trajectory-preference-v367.py'),source_verification_sha256=sha(R/'shared-pairs-v366-verification.json'),pair_sha256=sha(pairpath),draws_sha256=sha(dp),parents={str(seed):sha(R/f'trajectory-preference-v367-preference-{seed}.json') for seed in (17,29)},seeds=[17,29],arms=['fixed','refresh'],updates_each=400,actual_candidate_budget=1600,refresh_steps=[0,200],frozen_before_training=True,design='Same367preferenceparent, samearchitecture/objectivesbotharms: main1,extra/current/future.25,positive24pitchCE.1,reference-relative24pitchpreference.5. Same77genuinepositivepaths/sourcecontexts and draws. Both arms generateALL77rawgreedy24 at0and200; onlyrefresh adopts actualsame16/AB16 negatives, retaining previous bank otherwise. Fixed keeps originalv366negativebank. Ownfrozen367parent always computesreference under updatednegative. No optimizer restart at200. Both arms collectsamequerycount/computework; negatives and their timingcontexts differ intentionally. Repetition-positive labels unchanged. Paths preservefullobservedprogress, no futurelabels in input. All source gates and55exact64tests retained. No testprompt inTRAIN, inferencepatch/cap/retrieval. Atmosttwo collectionrounds inthisfixedtrial, notperpetualautotraining.',installed=False);p.e.c.t.b.t.role.freeze(R/'refresh-negative-v369-protocol.json',protocol);ph=sha(R/'refresh-negative-v369-protocol.json');np=json.loads((R/'macro-native-v325-protocol.json').read_text());cases=np['cases'];unique=[x for x in cases if x['name'] in set(np['greedy_unique_case_names'])];full=p.p.n.p.prior.p.previous.full_indices(records);results=[]
 for seed in (17,29):
  pr=json.loads((R/f'trajectory-preference-v367-preference-{seed}.json').read_text());path=b.A/pr['archive'];assert sha(path)==pr['archive_sha256']
  with tarfile.open(path) as tf:state=load(tf.extractfile('model.safetensors').read())
  initial=C/f'{seed}-initial.safetensors';save_file({k:v.contiguous() for k,v in state.items()},str(initial))
  for arm in ('fixed','refresh'):
   label=f'{arm}-{seed}';rp=R/f'refresh-negative-v369-{label}.json'
   if rp.exists():
    r=json.loads(rp.read_text());assert r['protocol_sha256']==ph;results.append(r);continue
   model=make(vocab,state,seed,'forecast');parent=make(vocab,state,seed,'forecast')
   for z in parent.parameters():z.requires_grad_(False)
   def save(m,opt,step,trace):
    save_file({k:v.contiguous() for k,v in m.state_dict().items()},str(C/f'{label}-{step}.safetensors'));torch.save(dict(optimizer=opt.state_dict(),rng=torch.get_rng_state(),step=step,**trace),C/f'{label}-{step}-optimizer.pt');print('TRAIN',label,step,trace['losses'][-1],flush=True)
   opt,trace,events=train_run(model,tensors,old_count,draws[str(seed)],rows,pairs,parent,seed,arm,callback=save);ep=A/f'{label}-refresh-events.json.gz';ep.write_bytes(gzip.compress(json.dumps(events,separators=(',',':')).encode(),mtime=0));source=p.e.source_scores(model,records,tensors,old_count);cohort=p.p.n.p.prior.p.previous.oldtrial.cohorts(model,records,tensors);curve=p.p.n.p.prior.p.p.curve(model,records,tensors,full);ni=p.p.n.native(model,vocab,cases,unique,A/f'{label}-native.json.gz');fi=p.p.n.F5(model,vocab,A/f'{label}-F5.json.gz');extended=p.p.exact64(model,vocab,unique,A/f'{label}-exact64.json.gz');p.A=A;mx=p.maximum(ni);fail=p.p.n.gates(source,ni,fi,curve,dict(cases24=extended['cases24']),pr,mx)
   if extended['AB8']>pr['exact64']['AB8']:fail.append('exact64/AB8_regression')
   w=C/f'{label}-400.safetensors';o=C/f'{label}-400-optimizer.pt';backup=A/f'{label}-initial-model-optimizer.tar.gz'
   with tarfile.open(backup,'w:gz') as tf:tf.add(initial,arcname='initial.safetensors');tf.add(w,arcname='model.safetensors');tf.add(o,arcname='optimizer.pt')
   r=dict(label=label,seed=seed,arm=arm,updates=400,protocol_sha256=ph,**trace,refresh_events=ep.name,refresh_events_sha256=sha(ep),adopted_by_round=[sum(x['adopted'] for x in event['rows']) for event in events],source=source,repeat_confusion=cohort,length_curve=curve,native=ni,F5=fi,exact64=extended,max_generated_same=mx,failures=fail,passes_local_gates=not fail,archive=backup.name,archive_sha256=sha(backup),initial_sha256=sha(initial),weights_sha256=sha(w),optimizer_sha256=sha(o),independent_replay_pending=True,installed=False);write(rp,r);results.append(r);print('DONE',label,'MAX',mx,'64',extended,'FAIL',fail,flush=True)
 comparisons=[]
 for seed in (17,29):
  a=next(x for x in results if x['seed']==seed and x['arm']=='refresh');c=next(x for x in results if x['seed']==seed and x['arm']=='fixed');comparisons.append(dict(seed=seed,refresh_vs_fixed=p.e.compare(a['source'],a['native'],c['source'],c['native']),identical_token_traces=a['input_tokens']==c['input_tokens'],identical_rng_traces=a['rng_sha256']==c['rng_sha256']))
 write(R/'refresh-negative-v369-training.json',dict(complete=True,actual_candidate_updates=1600,results=[dict(label=x['label'],report=f"refresh-negative-v369-{x['label']}.json") for x in results],comparisons=comparisons,independent_replay_pending=True,installed=False,musicality_verified=False))
if __name__=='__main__':main()
