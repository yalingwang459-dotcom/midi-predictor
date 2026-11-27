"""Matched real multi-horizon supervision, one-note inference, no synthetic preference labels."""
import gzip,hashlib,importlib.util,json,random,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load,load_file,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('chain',ROOT/'scripts/prepare-real-future-v361.py');chain=importlib.util.module_from_spec(sp);sp.loader.exec_module(chain)
n=chain.p.n;e=n.e;R=n.R;A=ROOT/'training/research-archives/real-future-v362';C=Path('/workspace/pretrained-model-cache/real-future-v362');sha=n.p.sha;write=n.p.write
from training.future_phrase_v361 import make,HORIZONS
from training.authentic_lengths_v350 import crop

def future_draws(rows,seed):
 rng=random.Random(seed+362500);groups=sorted({r['group'] for r in rows});pools={g:[j for j,r in enumerate(rows) if r['group']==g] for g in groups}
 return [dict(rows=[rng.choice(pools[g]) for g in groups],lengths=[rng.choice((2,4,8,16)) for g in groups]) for _ in range(600)]

def train_run(model,tensors,old_count,main,extra,queries,rows,seed,arm,expected=None,callback=None):
 torch.set_num_threads(4);core=[x for name,x in model.named_parameters() if not name.startswith('future_pitch.')];future=list(model.future_pitch.parameters());opt=torch.optim.AdamW([dict(params=core,weight_decay=.01),dict(params=future,weight_decay=0.)],lr=.0001);trace={k:[] for k in ('losses','base_losses','extra_losses','current_losses','future_losses','input_tokens','rng_sha256')}
 for step,(ids,ex,q) in enumerate(zip(main,extra,queries)):
  torch.manual_seed(seed+362000+step);model.train();opt.zero_grad(set_to_none=True);features={k:tensors[k][ids] for k in ('pitch','interval','numeric','lengths')};base=n.p.prior.objective(model,features,tensors['y'][ids]);xf=crop(tensors,ex['ids'],ex['lengths']);xl=n.p.prior.objective(model,xf,tensors['y'][ex['ids']]);ri=[old_count+rows[j]['source_position']*6+5 for j in q['rows']];f=crop(tensors,ri,q['lengths']);local=list(range(5));h=model.encode(f['pitch'],f['interval'],f['numeric'],f['lengths']);last=f['pitch'][torch.arange(5),f['lengths']-1];y=tensors['y'][ri];p=model.pitch_logits(h,last);_,d,w,interval=model.heads(h,y[:,0],y[:,1]);ce=torch.nn.functional.cross_entropy;current=ce(p,y[:,0])+.25*(ce(d,y[:,1])+ce(w,y[:,2])+ce(interval,y[:,3]));targets=torch.tensor([[rows[j]['future'][k-1]['pitch'] for k in HORIZONS] for j in q['rows']]);fl=torch.stack([ce(z,targets[:,k]) for k,z in enumerate(model.future_logits(h,last))]).mean();value=base+.25*xl+.25*current+(0. if arm=='control' else .25)*fl;value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
  for key,z in [('losses',float(value.detach())),('base_losses',float(base.detach())),('extra_losses',float(xl.detach())),('current_losses',float(current.detach())),('future_losses',float(fl.detach())),('input_tokens',int(features['lengths'].sum()+xf['lengths'].sum()+f['lengths'].sum())),('rng_sha256',hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest())]:
   trace[key].append(z)
   if expected is not None:assert z==expected[key][step],(step,key)
  if callback and (step+1)%100==0:callback(model,opt,step+1,trace)
 return opt,trace

def maximum(info):
 data=json.loads(gzip.decompress((A/info['archive']).read_bytes()));return {policy:max(max(len(list(g)) for _,g in n.itertools.groupby([x['on']['pitch'] for x in row['pairs']])) for row in items) for policy,items in data.items()}

def exact64(model,vocab,cases,path):
 model.eval();torch.set_num_threads(1);data=[e.attach(n.generate(model,c,vocab,'greedy',64),c) for c in cases];path.write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0));return dict(archive=path.name,sha256=sha(path),max_generated_same=max(max(len(list(g)) for _,g in n.itertools.groupby([z['on']['pitch'] for z in row['pairs']])) for row in data),cases24=sum(any(len(list(g))>=24 for _,g in n.itertools.groupby([z['on']['pitch'] for z in row['pairs']])) for row in data),Same8=sum(x['flags']['same8'] for x in data),AB8=sum(x['flags']['alternating8'] for x in data))

def main():
 records,vocab,tensors,old_count,*_=e.setup();A.mkdir(exist_ok=True);C.mkdir(exist_ok=True);prep=json.loads((R/'real-future-v361-preparation.json').read_text());assert prep['implementation_sha256']==sha(ROOT/'scripts/prepare-real-future-v361.py');path=chain.A/prep['rows_archive'];assert sha(path)==prep['rows_sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));original=json.loads((R/'solo-expansion-v340-draws.json').read_text());draws={};parents={}
 for seed in (17,29):
  draws[str(seed)]=dict(main=[x['expanded'] for x in original[str(seed)][48:648]],extra=n.p.prior.p.extra_draws(records,tensors,seed+8000),queries=future_draws(rows,seed));parents[str(seed)]=sha(R/f'observed-progress-v358-progress-{seed}.json')
 dp=A/'draws.json.gz';dp.write_bytes(gzip.compress(json.dumps(draws,separators=(',',':')).encode(),mtime=0));protocol=dict(date='2026-11-27',seeds=[17,29],arms=['control','future'],updates_each=600,implementation_sha256=sha(Path(__file__)),model_sha256=sha(ROOT/'training/future_phrase_v361.py'),preparation_sha256=sha(R/'real-future-v361-preparation.json'),draws_sha256=sha(dp),parents=parents,lr=.0001,auxiliary_coefficient=.25,horizons=list(HORIZONS),frozen_before_candidate_training=True,
  design='Same358progressparent, main72fullweight1 plus identical18sparseextraweight.25. Add5authenticcurrentqueries/step,onepergroup, lengths2/4/8/16, samecurrentfullnoteCEweight.25botharms. Samefutureheads initialized fromparentintervalhead,botharmscomputefutureCE; onlyfuturearmadds.25meanCEofrealnext2/4/8/16pitch, relativetoCURRENTobservedanchor, nofutureinputs. Futureheadweightdecay0; controlheadsremaininitial. Inference usesexistingfirstpitch/duration/wait heads only, nofutureplanning/search/repair.',
  prior='Revisits v113/v191 and older future-note auxiliary ideas in current complete-note/data lineage; not newmethod or guaranteed cure. v360fivegroupnegativepreference coverage failed; no preference training or relaxednegativecriterion. This new objective uses unfiltered genuinefuturelabels instead.',gates='Keep ownparent andmatchedcontrol source/NLL/cohorts,TRAINexit>=70%/continue>=90%,F5generatedSame8zero,noordinarygenerated24;all55EXACTtimedprefixes64stepmusthavezero24same. Curvesnonregressionreported,notnewblindtest. AuxiliaryTRAINfitisnotmusicalquality. NoautomaticStudio/Mac/commercialapproval.',installed=False)
 e.c.t.b.t.role.freeze(R/'real-future-v362-protocol.json',protocol);ph=sha(R/'real-future-v362-protocol.json');np=json.loads((R/'macro-native-v325-protocol.json').read_text());cases=np['cases'];names=set(np['greedy_unique_case_names']);unique=[x for x in cases if x['name'] in names];full=n.p.prior.p.previous.full_indices(records);results=[]
 for seed in (17,29):
  parent=json.loads((R/f'observed-progress-v358-progress-{seed}.json').read_text());archive=n.A/parent['archive'];assert sha(archive)==parent['archive_sha256']
  with tarfile.open(archive) as tf:state=load(tf.extractfile('model.safetensors').read())
  initial=C/f'seed{seed}-initial.safetensors';m=make(vocab,state);save_file({k:v.contiguous() for k,v in m.state_dict().items()},str(initial));assert all(torch.equal(v,m.state_dict()[k]) for k,v in state.items())
  for arm in ('control','future'):
   label=f'{arm}-{seed}';rp=R/f'real-future-v362-{label}.json'
   if rp.exists():
    r=json.loads(rp.read_text());assert r['protocol_sha256']==ph;results.append(r);continue
   model=make(vocab,load_file(str(initial)))
   def save(m,opt,step,trace):
    save_file({k:v.contiguous() for k,v in m.state_dict().items()},str(C/f'{label}-{step}.safetensors'));torch.save(dict(optimizer=opt.state_dict(),rng=torch.get_rng_state(),step=step,**trace),C/f'{label}-{step}-optimizer.pt');print('TRAIN',label,step,trace['losses'][-1],trace['future_losses'][-1],flush=True)
   d=draws[str(seed)];opt,trace=train_run(model,tensors,old_count,d['main'],d['extra'],d['queries'],rows,seed,arm,callback=save);source=e.source_scores(model,records,tensors,old_count);cohort=n.p.prior.p.previous.oldtrial.cohorts(model,records,tensors);curve=n.p.prior.p.p.curve(model,records,tensors,full);ni=n.native(model,vocab,cases,unique,A/f'{label}-native.json.gz');fi=n.F5(model,vocab,A/f'{label}-F5.json.gz');extended=exact64(model,vocab,unique,A/f'{label}-exact64.json.gz');mx=maximum(ni);fail=n.gates(source,ni,fi,curve,dict(cases24=extended['cases24']),parent,mx);w=C/f'{label}-600.safetensors';o=C/f'{label}-600-optimizer.pt';backup=A/f'{label}-initial-model-optimizer.tar.gz'
   with tarfile.open(backup,'w:gz') as tf:tf.add(initial,arcname='initial.safetensors');tf.add(w,arcname='model.safetensors');tf.add(o,arcname='optimizer.pt')
   r=dict(label=label,seed=seed,arm=arm,updates=600,protocol_sha256=ph,**trace,source=source,repeat_confusion=cohort,length_curve=curve,native=ni,F5=fi,exact64=extended,max_generated_same=mx,failures=fail,passes_local_gates=not fail,archive=backup.name,archive_sha256=sha(backup),initial_sha256=sha(initial),weights_sha256=sha(w),optimizer_sha256=sha(o),independent_replay_pending=True,installed=False);write(rp,r);results.append(r);print('DONE',label,'MAX',mx,'EXACT64',extended,'FAIL',fail,flush=True)
 comparisons=[]
 for seed in (17,29):
  a=next(x for x in results if x['seed']==seed and x['arm']=='control');b=next(x for x in results if x['seed']==seed and x['arm']=='future');assert a['input_tokens']==b['input_tokens'];comparisons.append(dict(seed=seed,future_vs_control=e.compare(b['source'],b['native'],a['source'],a['native']),per_step_rng_end_states_equal=a['rng_sha256']==b['rng_sha256']))
 write(R/'real-future-v362-training.json',dict(complete=True,actual_candidate_updates=2400,independent_replay_pending=True,results=[dict(label=x['label'],report=f"real-future-v362-{x['label']}.json") for x in results],comparisons=comparisons,installed=False,musicality_verified=False))
if __name__=='__main__':main()
