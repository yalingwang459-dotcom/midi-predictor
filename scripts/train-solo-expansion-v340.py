"""Matched old-only vs expanded solo repertoire; complete new-position exposure."""
import collections,gzip,hashlib,importlib.util,json,math,random,sys,tarfile
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load,load_file,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('canonical',ROOT/'scripts/train-canonical-wide-v338.py');c=importlib.util.module_from_spec(sp);sp.loader.exec_module(c)
from training.wide_note_model_v336 import WideNoteModel
from training.macro_note_model_v324 import note_arrays,qfloat,encode_batch
from training.relative_note_model_v329 import loss,score
from training.visible_repetition_v340 import visible_repetition,verify_boundaries
R=c.R;DATA=ROOT/'training/research-archives/solo-expansion-v339';A=ROOT/'training/research-archives/solo-expansion-v340';C=Path('/workspace/pretrained-model-cache/solo-expansion-v340');LENGTHS=(1,2,3,4,8,16);STEPS=1152

def setup():
 torch.use_deterministic_algorithms(True);torch.set_num_threads(4);verify_boundaries()
 assert json.loads((R/'solo-expansion-v339-verification.json').read_text())['complete']
 base=ROOT/'training/research-archives/macro-notes-v323/rows.json.gz';records=json.loads(gzip.decompress(base.read_bytes()));old_count=len(records);positions=json.loads(gzip.decompress((DATA/'positions.json.gz').read_bytes()));vocab=json.loads((DATA/'train-vocabulary.json').read_text());lookup={}
 for row,r in enumerate(positions):
  for length in LENGTHS:
   notes=r['input'][-length:];target={**r['target'],'interval_from_previous':r['target']['pitch']-notes[-1]['pitch']};lookup[row,length]=len(records)
   records.append(dict(metadata=dict(domain='solo',source_row=row,work_group=r['group'],source_fullhistory_kind=r['kind'],split='train',requested_length=length),input=dict(notes=notes),target=target))
 C.mkdir(exist_ok=True);cache=C/'dataset.safetensors';manifest=C/'dataset.json'
 identity=dict(base_sha256=c.t.b.t.role.sha(base),positions_sha256=c.t.b.t.role.sha(DATA/'positions.json.gz'),vocabulary_sha256=c.t.b.t.role.sha(DATA/'train-vocabulary.json'),implementation_sha256=c.t.b.t.role.sha(Path(__file__)))
 if cache.exists() and manifest.exists():
  meta=json.loads(manifest.read_text());assert meta['identity']==identity and c.t.b.t.role.sha(cache)==meta['sha256'];tensors=load_file(str(cache))
 else:
  n=len(records);p=np.zeros((n,16),dtype=np.int64);interval=np.full((n,16),255,dtype=np.int64);numeric=np.zeros((n,16,3),dtype=np.float32);lengths=np.zeros(n,dtype=np.int64);ys=np.zeros((n,4),dtype=np.int64)
  dm={str(Q(s)):i for i,s in enumerate(vocab['duration_quarters'])};wm={str(Q(s)):i for i,s in enumerate(vocab['wait_quarters'])}
  for row,r in enumerate(records):
   notes=r['input']['notes'];l=len(notes);lengths[row]=l;ps=[x['pitch'] for x in notes];p[row,:l]=ps;interval[row,1:l]=[b-a+127 for a,b in zip(ps,ps[1:])]
   numeric[row,:l]=[[math.log1p(qfloat(x['duration_quarters'])),math.log1p(0. if j==0 else qfloat(x['wait_quarters'])),x['velocity']/127] for j,x in enumerate(notes)]
   target=r['target'];ys[row]=[target['pitch'],dm.get(str(Q(target['duration_quarters'])),-1),wm.get(str(Q(target['wait_quarters'])),-1),target['pitch']-ps[-1]+127]
  tensors={k:torch.from_numpy(x) for k,x in dict(pitch=p,interval=interval,numeric=numeric,lengths=lengths,y=ys).items()};save_file(tensors,str(cache));c.t.b.t.role.write(manifest,dict(identity=identity,sha256=c.t.b.t.role.sha(cache)))
 for idx in range(0,len(records),max(1,len(records)//256)):
  a,b,d,l=note_arrays(records[idx]['input']['notes']);assert torch.equal(a,tensors['pitch'][idx]) and torch.equal(b,tensors['interval'][idx]) and torch.equal(d,tensors['numeric'][idx]) and l==int(tensors['lengths'][idx])
 assert all(bool((tensors['y'][i]>=0).all()) for i,r in enumerate(records) if r['metadata']['split']=='train')
 return records,vocab,tensors,old_count,positions,lookup

class Cycle:
 def __init__(self,items,seed):self.items=list(items);self.rng=random.Random(seed);self.pending=[];self.cursor=0
 def draw(self,n):
  out=[]
  while len(out)<n:
   if self.cursor==len(self.pending):self.pending=self.items[:];self.rng.shuffle(self.pending);self.cursor=0
   take=min(n-len(out),len(self.pending)-self.cursor);out.extend(self.pending[self.cursor:self.cursor+take]);self.cursor+=take
  return out

def draws_for(records,old_count,positions,solo_lookup,seed):
 rng=random.Random(seed+340000);old=records[:old_count];lookup={(r['metadata']['domain'],r['metadata']['source_row'],r['metadata']['requested_length']):i for i,r in enumerate(old)}
 pools={d:sorted({r['metadata']['source_row'] for r in old if r['metadata']['split']=='train' and r['metadata']['domain']==d}) for d in ('old','new')};strata={(d,k):[i for i,r in enumerate(old) if r['metadata']['split']=='train' and r['metadata']['domain']==d and r['metadata']['source_fullhistory_kind']==k and r['metadata']['requested_length']==16] for d in pools for k in ('repeat_exit','repeat_continue')}
 stream=Cycle(range(len(positions)),seed+340999);out=[]
 for _ in range(STEPS):
  vocal=[lookup['old',rng.choice(pools['old']),l] for l in LENGTHS for j in range(4)]
  common_instrument=[lookup['new',rng.choice(pools['new']),l] for l in LENGTHS]
  control=[lookup['new',rng.choice(pools['new']),l] for l in LENGTHS for j in range(3)]
  replay=[rng.choice(strata[d,k]) for d in pools for k in ('repeat_exit','repeat_continue') for j in range(6)]
  new=[solo_lookup[row,l] for row,l in zip(stream.draw(18),[l for l in LENGTHS for j in range(3)])]
  out.append(dict(control=vocal+common_instrument+control+replay,expanded=vocal+common_instrument+new+replay))
 return out

def make(vocab,parent_state):
 m=WideNoteModel(len(vocab['duration_quarters']),len(vocab['wait_quarters']),256);state=m.state_dict()
 for name in state:
  old=parent_state[name]
  if state[name].shape==old.shape:state[name]=old.clone()
  elif name in ('duration.weight','wait.weight'):
   state[name].zero_();state[name][:old.shape[0]]=old
  elif name in ('duration.bias','wait.bias'):
   state[name].fill_(-8.);state[name][:old.shape[0]]=old
  elif name=='duration_emb.weight':
   state[name].zero_();state[name][:old.shape[0]]=old
  else:raise AssertionError(name)
 m.load_state_dict(state,strict=True);return m

def source_scores(model,records,tensors,old_count):
 # Ordinary DEV and old L16 strata; new corpus TRAIN fit is not a heldout result.
 old_records=records[:old_count];dev=c.t.b.t.source_score(model,old_records,tensors);fit=c.t.b.cohort_scores(model,old_records,tensors,'train');solo={}
 for group in sorted({r['metadata']['work_group'] for r in records[old_count:]}):
  ids=[i for i in range(old_count,len(records)) if records[i]['metadata']['work_group']==group and records[i]['metadata']['requested_length']==16]
  solo[group]=score(model,tensors,ids)
 return dict(development=dev,old_TRAIN=fit,solo_TRAIN_L16=solo)

def attach(trace,case):
 prefix=[e['pitch'] for e in case['events'][::2]];p=[n['on']['pitch'] for n in trace['pairs']]
 return dict(trace,visible=visible_repetition(prefix,p))

def native(model,vocab,cases,unique,path):
 model.eval();torch.set_num_threads(1);data={policy:[attach(c.t.b.t.generate(model,case,vocab,policy),case) for case in (cases if policy=='sample' else unique)] for policy in ('sample','greedy')}
 path.write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0));summaries=[]
 for policy,rows in data.items():
  for suite in ('primary80','short30'):
   rr=[r for r in rows if r['suite']==suite];summaries.append(dict(policy=policy,suite=suite,n=len(rr),flags={k:sum(r['flags'][k] for r in rr) for k in ('same4','same8','alternating8')},visible={k:sum(r['visible'][k] for r in rr) for k in ('same8_touching_generated','same24_touching_generated','alternating8_touching_generated')},max_visible_same=max(r['visible']['longest_same_run_touching_generated'] for r in rr)))
 return dict(archive=path.name,sha256=c.t.b.t.role.sha(path),summaries=summaries)

def compare(source,native_score,reference_source,reference_native):
 f=c.t.b.t.gates(source['development'],native_score,reference_source['development'],reference_native)['failures']
 for x,y in zip(native_score['summaries'],reference_native['summaries']):
  for k in ('same8_touching_generated','same24_touching_generated','alternating8_touching_generated'):
   if x['visible'][k]>y['visible'][k]:f.append(x['policy']+'/'+x['suite']+'/'+k)
 return dict(passes_no_regression=not f,failures=f)

def run(model,tensors,batches,seed,callback=None,expected=None,resume=None):
 torch.set_num_threads(4);torch.manual_seed(seed+340000);opt=torch.optim.AdamW(model.parameters(),lr=.0001);losses=[];start=0
 if resume:
  model.load_state_dict(load_file(str(resume['weights'])),strict=True);state=torch.load(resume['optimizer'],map_location='cpu',weights_only=True);opt.load_state_dict(state['optimizer']);torch.set_rng_state(state['rng']);losses=state['losses'];start=state['step']
 for step in range(start,STEPS):
  model.train();opt.zero_grad(set_to_none=True);v=loss(model,tensors,batches[step]);losses.append(float(v.detach()))
  if expected is not None:assert losses[-1]==expected[step],step
  v.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
  if callback and (step+1)%192==0:callback(model,opt,step+1,losses)
 return opt,losses

def main():
 records,vocab,tensors,old_count,positions,lookup=setup();A.mkdir(exist_ok=True)
 draws={str(seed):draws_for(records,old_count,positions,lookup,seed) for seed in (17,29)};c.t.b.t.role.freeze(R/'solo-expansion-v340-draws.json',draws)
 nativep=json.loads((R/'macro-native-v325-protocol.json').read_text());cases=nativep['cases'];names=set(nativep['greedy_unique_case_names']);unique=[x for x in cases if x['name'] in names]
 protocol=dict(date='2026-11-26',seeds=[17,29],arms=['control','expanded'],updates_each=STEPS,lr=.0001,batch=72,
  parents={str(seed):c.t.b.t.role.sha(R/f'canonical-wide-v338-seed{seed}.json') for seed in (17,29)},dataset_preparation_sha256=c.t.b.t.role.sha(R/'solo-expansion-v339-protocol.json'),source_verification_sha256=c.t.b.t.role.sha(R/'solo-expansion-v339-verification.json'),
  draws_sha256=c.t.b.t.role.sha(R/'solo-expansion-v340-draws.json'),implementation_sha256=c.t.b.t.role.sha(Path(__file__)),visible_metric_sha256=c.t.b.t.role.sha(ROOT/'training/visible_repetition_v340.py'),vocabulary_sha256=c.t.b.t.role.sha(DATA/'train-vocabulary.json'),
  initialization='Same v338width256parent and appended TRAINonly19duration/18wait vocabulary in both arms. Preserve all old semantic rows/weights exactly. Extra outputweight0/bias-8 and durationembedding0. Initial timing probabilities can change due new categories, so initial expanded-vocab source/native baseline is measured; no claim exact parent sampling.',
  sampler='Common vocal24 + Torinesi6 + authentic old exit/continue replay24. Control extra18Torinesi; expanded replaces only those18with full-position permutation over19783solo targets. Same requested-length counts3/length in extra18. All new source positions seen at leastonce in20736draws per expanded run; not sixviewsperposition/complete convergence.',
  objective='Both same pitchCE+.25(durationCE+waitCE+intervalAuxCE), raw all128pitch decoding and positive-duration classes. No repeats banned/repaired, no hidden future inputs. No new sampler tuning.',
  evaluation='All oldDEV/oldTRAINL16strata/newsoloTRAINL16fits, fixed110sample+55uniquegreedy x24notes. New visible metrics include prefix tails touching generated notes; exclude prefix-only runs. Source/visible metrics, old exact-repeat retention and all timing labels stay inspectable; no new blind/cross-style/Mac proof.',
  gates='Against initial expanded-vocab parent and matched control: oldDEVpitchcorrect/NLL/cohorts and generated/visibleSame8/AB8/Same24 no worse; oldTRAINexit>=70%/genuine>=90% and background not worse. NewsoloL16TRAINaccuracy gain>=2pp over initial and matchedcontrol for bothseeds; TRAINgain not musicality. No automatic promotion; earlier v329genuine reference remains unresolved.',frozen_before_training=True,installed=False)
 c.t.b.t.role.freeze(R/'solo-expansion-v340-protocol.json',protocol);ph=c.t.b.t.role.sha(R/'solo-expansion-v340-protocol.json');results=[]
 for seed in (17,29):
  parent=json.loads((R/f'canonical-wide-v338-seed{seed}.json').read_text());archive=c.A/parent['archive'];assert c.t.b.t.role.sha(archive)==parent['archive_sha256']
  with tarfile.open(archive) as tar:state=load(tar.extractfile('model.safetensors').read())
  initial=C/f'seed{seed}-initial.safetensors';m=make(vocab,state)
  if initial.exists():assert all(torch.equal(v,load_file(str(initial))[k]) for k,v in m.state_dict().items())
  else:save_file({k:v.contiguous() for k,v in m.state_dict().items()},str(initial))
  baseline_source=source_scores(m,records,tensors,old_count);baseline_native=native(m,vocab,cases,unique,A/f'seed{seed}-initial-native.json.gz')
  for arm in ('control','expanded'):
   label=f'{arm}-{seed}';rp=R/f'solo-expansion-v340-{label}.json'
   if rp.exists():
    r=json.loads(rp.read_text());assert r['protocol_sha256']==ph;results.append(r);continue
   model=make(vocab,state);batches=[r[arm] for r in draws[str(seed)]];resume=None
   for step in range(192,STEPS+1,192):
    meta=C/f'{label}-{step}.json'
    if meta.exists():
     info=json.loads(meta.read_text());assert info['protocol_sha256']==ph and c.t.b.t.role.sha(Path(info['weights']))==info['weights_sha256'] and c.t.b.t.role.sha(Path(info['optimizer']))==info['optimizer_sha256'];resume=info
   def save(m,o,step,losses):
    weight=C/f'{label}-{step}.safetensors';optimizer=C/f'{label}-{step}-optimizer.pt';tmp=Path(str(weight)+'.tmp');save_file({k:v.contiguous() for k,v in m.state_dict().items()},str(tmp));tmp.replace(weight);tmp=Path(str(optimizer)+'.tmp');torch.save(dict(optimizer=o.state_dict(),rng=torch.get_rng_state(),step=step,losses=losses),tmp);tmp.replace(optimizer)
    c.t.b.t.role.write(C/f'{label}-{step}.json',dict(weights=str(weight),optimizer=str(optimizer),weights_sha256=c.t.b.t.role.sha(weight),optimizer_sha256=c.t.b.t.role.sha(optimizer),protocol_sha256=ph));print('TRAIN',label,step,losses[-1],flush=True)
   opt,losses=run(model,tensors,batches,seed,save,resume=resume);source=source_scores(model,records,tensors,old_count);n=native(model,vocab,cases,unique,A/f'{label}-native.json.gz');gate=compare(source,n,baseline_source,baseline_native);fail=list(gate['failures'])
   for d in ('old','new'):
    a=source['old_TRAIN'][d]
    if a['repeat_exit']['correct']/a['repeat_exit']['n']<.7:fail.append(d+'/TRAINexit_below70pct')
    if a['repeat_continue']['correct']/a['repeat_continue']['n']<.9:fail.append(d+'/TRAINcontinue_below90pct')
    if a['background']['correct']<baseline_source['old_TRAIN'][d]['background']['correct']:fail.append(d+'/TRAINbackground')
   weights=C/f'{label}-{STEPS}.safetensors';optimizer=C/f'{label}-{STEPS}-optimizer.pt';backup=A/f'{label}-initial-model-optimizer.tar.gz'
   with tarfile.open(backup,'w:gz') as tar:tar.add(initial,arcname='initial.safetensors');tar.add(weights,arcname='model.safetensors');tar.add(optimizer,arcname='optimizer.pt')
   r=dict(label=label,seed=seed,arm=arm,protocol_sha256=ph,updates=STEPS,losses=losses,parameters=sum(p.numel() for p in model.parameters()),baseline_source=baseline_source,baseline_native=baseline_native,source=source,native=n,failures=fail,passes_retention=not fail,
    archive=backup.name,archive_sha256=c.t.b.t.role.sha(backup),initial_sha256=c.t.b.t.role.sha(initial),weights_sha256=c.t.b.t.role.sha(weights),optimizer_sha256=c.t.b.t.role.sha(optimizer),independent_replay_pending=True,installed=False)
   c.t.b.t.role.write(rp,r);results.append(r);print('DONE',label,'FAIL',fail,'NATIVE',n['summaries'],flush=True)
 comparisons=[]
 for seed in (17,29):
  old=next(r for r in results if r['seed']==seed and r['arm']=='control');new=next(r for r in results if r['seed']==seed and r['arm']=='expanded')
  def accuracy(r,baseline=False):
   scores=r['baseline_source' if baseline else 'source']['solo_TRAIN_L16'];return sum(x['correct'] for x in scores.values())/sum(x['n'] for x in scores.values())
  comparisons.append(dict(seed=seed,expanded_vs_control=compare(new['source'],new['native'],old['source'],old['native']),new_solo_TRAIN_accuracy=accuracy(new),control_solo_TRAIN_accuracy=accuracy(old),initial_solo_TRAIN_accuracy=accuracy(new,True),TRAINgain_atleast2pp=accuracy(new)>=max(accuracy(old),accuracy(new,True))+.02))
 c.t.b.t.role.write(R/'solo-expansion-v340-training.json',dict(complete=True,actual_candidate_updates=STEPS*4,independent_replay_pending=True,new_source_positions=len(positions),results=[dict(label=r['label'],report=f"solo-expansion-v340-{r['label']}.json") for r in results],comparisons=comparisons,installed=False,musicality_verified=False))
if __name__=='__main__':main()
