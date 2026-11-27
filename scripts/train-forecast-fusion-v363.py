"""Three matched readout controls; real future forecasts enter current decisions causally."""
import gzip,hashlib,importlib.util,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load,load_file,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('previous',ROOT/'scripts/train-real-future-v362.py');p=importlib.util.module_from_spec(sp);sp.loader.exec_module(p)
e=p.e;R=p.R;A=ROOT/'training/research-archives/forecast-fusion-v363';C=Path('/workspace/pretrained-model-cache/forecast-fusion-v363');sha=p.sha;write=p.write;STEPS=400
from training.forecast_fusion_v363 import make
from training.future_phrase_v361 import HORIZONS
from training.authentic_lengths_v350 import crop

def train_run(model,tensors,old_count,d,rows,seed,expected=None,callback=None):
 torch.set_num_threads(4);core=[x for name,x in model.named_parameters() if not name.startswith('future_pitch.')];opt=torch.optim.AdamW([dict(params=core,weight_decay=.01),dict(params=list(model.future_pitch.parameters()),weight_decay=0.)],lr=.0001);trace={k:[] for k in ('losses','base_losses','extra_losses','current_losses','future_losses','input_tokens','rng_sha256')}
 for step,(ids,ex,q) in enumerate(zip(d['main'],d['extra'],d['queries'])):
  torch.manual_seed(seed+363000+step);model.train();opt.zero_grad(set_to_none=True);features={k:tensors[k][ids] for k in ('pitch','interval','numeric','lengths')};base=p.n.p.prior.objective(model,features,tensors['y'][ids]);xf=crop(tensors,ex['ids'],ex['lengths']);xl=p.n.p.prior.objective(model,xf,tensors['y'][ex['ids']]);ri=[old_count+rows[j]['source_position']*6+5 for j in q['rows']];f=crop(tensors,ri,q['lengths']);hb=model.encode_base(f['pitch'],f['interval'],f['numeric'],f['lengths']);last=f['pitch'][torch.arange(5),f['lengths']-1];h=model.fuse(hb,last);y=tensors['y'][ri];pitch=model.pitch_logits(h,last);_,duration,wait,interval=model.heads(h,y[:,0],y[:,1]);ce=torch.nn.functional.cross_entropy;current=ce(pitch,y[:,0])+.25*(ce(duration,y[:,1])+ce(wait,y[:,2])+ce(interval,y[:,3]));targets=torch.tensor([[rows[j]['future'][k-1]['pitch'] for k in HORIZONS] for j in q['rows']]);future=torch.stack([ce(z,targets[:,k]) for k,z in enumerate(model.future_logits(hb,last))]).mean();value=base+.25*(xl+current+future);value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
  for key,z in [('losses',float(value.detach())),('base_losses',float(base.detach())),('extra_losses',float(xl.detach())),('current_losses',float(current.detach())),('future_losses',float(future.detach())),('input_tokens',int(features['lengths'].sum()+xf['lengths'].sum()+f['lengths'].sum())),('rng_sha256',hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest())]:
   trace[key].append(z)
   if expected is not None:assert z==expected[key][step],(step,key)
  if callback and (step+1)%100==0:callback(model,opt,step+1,trace)
 return opt,trace

def maximum(info):
 data=json.loads(gzip.decompress((A/info['archive']).read_bytes()));return {policy:max(max(len(list(g)) for _,g in p.n.itertools.groupby([x['on']['pitch'] for x in row['pairs']])) for row in items) for policy,items in data.items()}

def main():
 records,vocab,tensors,old_count,*_=e.setup();A.mkdir(exist_ok=True);C.mkdir(exist_ok=True);prep=json.loads((R/'real-future-v361-preparation.json').read_text());path=p.chain.A/prep['rows_archive'];assert sha(path)==prep['rows_sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));orig=json.loads((R/'solo-expansion-v340-draws.json').read_text());draws={str(seed):dict(main=[x['expanded'] for x in orig[str(seed)][648:1048]],extra=p.n.p.prior.p.extra_draws(records,tensors,seed+12000)[:400],queries=p.future_draws(rows,seed+4000)[:400]) for seed in (17,29)};dp=A/'draws.json.gz';dp.write_bytes(gzip.compress(json.dumps(draws,separators=(',',':')).encode(),mtime=0))
 protocol=dict(date='2026-11-27',seeds=[17,29],arms=['zero','generic','forecast'],updates_each=400,total_new_candidate_updates=2400,implementation_sha256=sha(Path(__file__)),model_sha256=sha(ROOT/'training/forecast_fusion_v363.py'),draws_sha256=sha(dp),future_data_sha256=sha(R/'real-future-v361-preparation.json'),parents={str(seed):sha(R/f'real-future-v362-future-{seed}.json') for seed in (17,29)},frozen_before_training=True,
  design='Same362futureparent, addzero512to256fusion andsamefrozenrandom4x255x256bufferinALLarms. Zero feeds0, generic fixedrandom-projection softmax features, forecast learnedreal-future2/4/8/16softmax features; bothfeaturefamilies computedandcenter/RMSnormalized before selection. FutureauxiliaryCE.25retained ALLarms and appliedtobasehidden, notfusedhidden, matching the actual forecast consumed by fusion. Main72+extra18+5currentqueries/weights retained. No gold future input, outputrepair/search/cap. Equaltrainableparametercount,sourcepositions/inputtokens/seeds; randomfeatures not perfect semantic/distribution isolate.',
  inference='encode_base uses past including observedprogress; learnedfusion uses PREDICTED futureprobabilities fromthatbase, then normalcurrentpitch/duration/wait heads. Returns one next note. Generic/zero controls compute samefeaturefamilies. No claim algorithm is novel or futuresemantics alone causal without beating both controls.',gates='Ownparentandmatchedcontrols source/NLL/cohorts/native retention,TRAINexit70%/continue90%,F5Same8zero,noordinary24,all55exactprefix64zero24andnoAB8regression. Localgatesnotlistening/blind/Mac/commercialapproval;noautomaticStudio.',installed=False)
 e.c.t.b.t.role.freeze(R/'forecast-fusion-v363-protocol.json',protocol);ph=sha(R/'forecast-fusion-v363-protocol.json');np=json.loads((R/'macro-native-v325-protocol.json').read_text());cases=np['cases'];names=set(np['greedy_unique_case_names']);unique=[x for x in cases if x['name'] in names];full=p.n.p.prior.p.previous.full_indices(records);results=[]
 for seed in (17,29):
  parent=json.loads((R/f'real-future-v362-future-{seed}.json').read_text());archive=p.A/parent['archive'];assert sha(archive)==parent['archive_sha256']
  with tarfile.open(archive) as tf:state=load(tf.extractfile('model.safetensors').read())
  m=make(vocab,state,seed,'forecast');initial=C/f'seed{seed}-initial.safetensors';save_file({k:v.contiguous() for k,v in m.state_dict().items()},str(initial));assert int(torch.count_nonzero(m.fusion.weight))==0;assert all(torch.equal(x,m.state_dict()[k]) for k,x in state.items());assert e.source_scores(m,records,tensors,old_count)==parent['source']
  for arm in ('zero','generic','forecast'):
   label=f'{arm}-{seed}';rp=R/f'forecast-fusion-v363-{label}.json'
   if rp.exists():
    r=json.loads(rp.read_text());assert r['protocol_sha256']==ph;results.append(r);continue
   model=make(vocab,load_file(str(initial)),seed,arm)
   def save(m,opt,step,trace):
    save_file({k:v.contiguous() for k,v in m.state_dict().items()},str(C/f'{label}-{step}.safetensors'));torch.save(dict(optimizer=opt.state_dict(),rng=torch.get_rng_state(),step=step,**trace),C/f'{label}-{step}-optimizer.pt');print('TRAIN',label,step,trace['losses'][-1],flush=True)
   opt,trace=train_run(model,tensors,old_count,draws[str(seed)],rows,seed,callback=save);source=e.source_scores(model,records,tensors,old_count);cohort=p.n.p.prior.p.previous.oldtrial.cohorts(model,records,tensors);curve=p.n.p.prior.p.p.curve(model,records,tensors,full);ni=p.n.native(model,vocab,cases,unique,A/f'{label}-native.json.gz');fi=p.n.F5(model,vocab,A/f'{label}-F5.json.gz');extended=p.exact64(model,vocab,unique,A/f'{label}-exact64.json.gz');mx=maximum(ni);fail=p.n.gates(source,ni,fi,curve,dict(cases24=extended['cases24']),parent,mx)
   if extended['AB8']>parent['exact64']['AB8']:fail.append('exact64/AB8_regression')
   w=C/f'{label}-400.safetensors';o=C/f'{label}-400-optimizer.pt';backup=A/f'{label}-initial-model-optimizer.tar.gz'
   with tarfile.open(backup,'w:gz') as tf:tf.add(initial,arcname='initial.safetensors');tf.add(w,arcname='model.safetensors');tf.add(o,arcname='optimizer.pt')
   r=dict(label=label,seed=seed,arm=arm,updates=400,protocol_sha256=ph,**trace,source=source,repeat_confusion=cohort,length_curve=curve,native=ni,F5=fi,exact64=extended,max_generated_same=mx,fusion_weight_norm=float(model.fusion.weight.detach().norm()),failures=fail,passes_local_gates=not fail,archive=backup.name,archive_sha256=sha(backup),initial_sha256=sha(initial),weights_sha256=sha(w),optimizer_sha256=sha(o),independent_replay_pending=True,installed=False);write(rp,r);results.append(r);print('DONE',label,'MAX',mx,'64',extended,'FAIL',fail,flush=True)
 comparisons=[]
 for seed in (17,29):
  target=next(x for x in results if x['seed']==seed and x['arm']=='forecast');controls=[x for x in results if x['seed']==seed and x['arm']!='forecast'];comparisons.append(dict(seed=seed,forecast_vs_controls={x['arm']:e.compare(target['source'],target['native'],x['source'],x['native']) for x in controls},identical_token_traces=all(x['input_tokens']==target['input_tokens'] for x in controls),identical_rng_traces=all(x['rng_sha256']==target['rng_sha256'] for x in controls)))
 write(R/'forecast-fusion-v363-training.json',dict(complete=True,actual_candidate_updates=2400,results=[dict(label=x['label'],report=f"forecast-fusion-v363-{x['label']}.json") for x in results],comparisons=comparisons,independent_replay_pending=True,installed=False,musicality_verified=False))
if __name__=='__main__':main()
