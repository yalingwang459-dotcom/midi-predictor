"""TRAIN-only vocal knowledge retention after solo expansion; single-model inference."""
import gzip,importlib.util,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load,load_file,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('expanded',ROOT/'scripts/train-solo-expansion-v340.py');e=importlib.util.module_from_spec(sp);sp.loader.exec_module(e)
from training.wide_note_model_v336 import WideNoteModel
from training.relative_note_model_v329 import RelativeNoteModel,logits
from training.macro_note_model_v324 import load_data,encode_batch
R=e.R;A=ROOT/'training/research-archives/retain-vocal-v342';C=Path('/workspace/pretrained-model-cache/retain-vocal-v342');STEPS=576

def make(vocab,state):
 model=WideNoteModel(len(vocab['duration_quarters']),len(vocab['wait_quarters']),256);model.load_state_dict(state,strict=True);return model

def teacher_model(seed):
 p=json.loads((R/f'relative-readout-v329-relative-{seed}.json').read_text());path=e.c.t.b.t.ARCHIVE/p['archive'];assert e.c.t.b.t.role.sha(path)==p['archive_sha256']
 with tarfile.open(path) as tar:state=load(tar.extractfile('model.safetensors').read())
 old_vocab=json.loads((ROOT/'training/research-archives/macro-notes-v323/train-vocabulary.json').read_text());m=RelativeNoteModel(len(old_vocab['duration_quarters']),len(old_vocab['wait_quarters']),'relative');m.load_state_dict(state,strict=True);m.eval();return m,p['archive_sha256']

def teacher_cache(seed,records,tensors,ids):
 path=A/f'teacher{seed}.safetensors';model,digest=teacher_model(seed)
 if path.exists():
  data=load_file(str(path));assert data['ids'].tolist()==ids
 else:
  rows=[];torch.set_num_threads(4)
  with torch.inference_mode():
   for start in range(0,len(ids),256):rows.append(logits(model,tensors,ids[start:start+256])[1].log_softmax(-1))
  data=dict(ids=torch.tensor(ids),logprob=torch.cat(rows));save_file(data,str(path))
 # Check every cached value with the same batching in a fresh teacher instance.
 rows=[]
 with torch.inference_mode():
  for start in range(0,len(ids),256):rows.append(logits(model,tensors,ids[start:start+256])[1].log_softmax(-1))
 live=torch.cat(rows);error=float((live-data['logprob']).abs().max());assert error<=2e-5
 return data,digest,error

def train_run(model,tensors,batches,seed,weight,teacher,teacher_index,expected=None,callback=None):
 torch.set_num_threads(4);torch.manual_seed(seed+342000);opt=torch.optim.AdamW(model.parameters(),lr=.0001);losses=[];kls=[];anchor_counts=[]
 for step,ids in enumerate(batches):
  model.train();opt.zero_grad(set_to_none=True);h,p=logits(model,tensors,ids);y=tensors['y'][ids];_,d,w,interval=model.heads(h,y[:,0],y[:,1]);ce=torch.nn.functional.cross_entropy
  base=ce(p,y[:,0])+.25*(ce(d,y[:,1])+ce(w,y[:,2])+ce(interval,y[:,3]))
  mapped=teacher_index[ids];valid=mapped>=0;assert bool(valid.any())
  kl=torch.nn.functional.kl_div(p[valid].log_softmax(-1),teacher['logprob'][mapped[valid]],reduction='batchmean',log_target=True)
  value=base+weight*kl;losses.append(float(value.detach()));kls.append(float(kl.detach()));anchor_counts.append(int(valid.sum()))
  if expected is not None:assert losses[-1]==expected['losses'][step] and kls[-1]==expected['kls'][step] and anchor_counts[-1]==expected['anchor_counts'][step],step
  value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
  if callback and (step+1)%192==0:callback(model,opt,step+1,losses,kls,anchor_counts)
 return opt,dict(losses=losses,kls=kls,anchor_counts=anchor_counts)

def f5_native(model,vocab,path):
 spec=importlib.util.spec_from_file_location('F5',ROOT/'scripts/audit-f5-visible-v341.py');f5=importlib.util.module_from_spec(spec);spec.loader.exec_module(f5)
 model.eval();torch.set_num_threads(1);data={policy:[e.attach(e.c.t.b.t.generate(model,x,vocab,policy),x) for x in f5.cases() if policy=='sample' or x['seed']==17] for policy in ('sample','greedy')}
 path.write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0));summaries={policy:dict(n=len(rows),generated_same8=sum(r['flags']['same8'] for r in rows),visible_same8=sum(r['visible']['same8_touching_generated'] for r in rows),visible_same24=sum(r['visible']['same24_touching_generated'] for r in rows),max_visible_same=max(r['visible']['longest_same_run_touching_generated'] for r in rows)) for policy,rows in data.items()}
 return dict(archive=path.name,sha256=e.c.t.b.t.role.sha(path),summaries=summaries)

def main():
 records,vocab,tensors,old_count,positions,lookup=e.setup();A.mkdir(exist_ok=True);C.mkdir(exist_ok=True)
 # Explicitly verify that NumPy feature assembly in v340 preserved every old input bit.
 _,_,old=load_data(ROOT)
 preservation={key:torch.equal(old[key],tensors[key][:old_count]) for key in ('pitch','interval','numeric','lengths')};assert all(preservation.values());del old
 ids=[i for i,r in enumerate(records[:old_count]) if r['metadata']['split']=='train' and r['metadata']['domain']=='old' and r['metadata']['requested_length'] in (4,8,16) and r['metadata']['source_fullhistory_kind']!='repeat_exit'];assert len(ids)==13803
 draws=json.loads((R/'solo-expansion-v340-draws.json').read_text());batches={str(seed):[x['expanded'] for x in draws[str(seed)][:STEPS]] for seed in (17,29)}
 teacher_index=torch.full((len(records),),-1,dtype=torch.long);teacher_index[ids]=torch.arange(len(ids));caches={};teacher_info={}
 for seed in (17,29):
  data,digest,error=teacher_cache(seed,records,tensors,ids);caches[seed]=data;teacher_info[str(seed)]=dict(teacher_archive_sha256=digest,cache_sha256=e.c.t.b.t.role.sha(A/f'teacher{seed}.safetensors'),rows=len(ids),max_live_logprob_error=error)
  print('CACHE_VERIFIED',seed,teacher_info[str(seed)],flush=True)
 p=dict(date='2026-11-27',seeds=[17,29],arms=dict(control=0.,retain=1.),updates_each=STEPS,lr=.0001,batch=72,
  parents={str(seed):e.c.t.b.t.role.sha(R/f'solo-expansion-v340-expanded-{seed}.json') for seed in (17,29)},teachers=teacher_info,old_input_feature_preservation=preservation,
  source_implementation_sha256=e.c.t.b.t.role.sha(ROOT/'scripts/train-solo-expansion-v340.py'),implementation_sha256=e.c.t.b.t.role.sha(Path(__file__)),draws_sha256=e.c.t.b.t.role.sha(R/'solo-expansion-v340-draws.json'),
  design='Both same expandedv340parent, first576expandedbatches and supervisedfullobjective, newoptimizer/dropoutstream. RetainaddsKL(qteacher||pstudent),temperature1/coefficient1, averagedovereligibleanchors; controlcomputessameKLwithcoefficient0. No inferenceteacher/rerank/repair.',
  anchor_selection='Old vocal TRAIN only, requestedlength4/8/16, exclude source repeat_exit cohort. Kind is used to select TRAINloss anchors, never a modelinput. Teacher sees past-only128pitchfeatures. No DEV/newsolo/F5 teacher or gold targets in forward. Chosen old teacher has known source retention strengths but poor native output; not musicality oracle.',
  prior='Revisits v309-style training retention on newmacro/widened/expandedcorpus lineage. Not a claim of new distillation or guaranteed loop solution. No coefficient search.',
  gates='Against initialexpandedparent and matchedcontrol, retain all oldDEVpitchcorrect/NLL/cohorts/generated+visibleloops; oldTRAINexit>=70%/genuine>=90%/backgroundretain and newsoloTRAINnotworse; F5visibleSame8/Same24notregress. Additionally oldDEVgenuine needs >=8more correct than parent AND control in both seeds for meaningful gain. Diagnostics not music/Mac/blind proof; no promotion.',
  frozen_before_candidate_training=True,installed=False)
 e.c.t.b.t.role.freeze(R/'retain-vocal-v342-protocol.json',p);ph=e.c.t.b.t.role.sha(R/'retain-vocal-v342-protocol.json');nativep=json.loads((R/'macro-native-v325-protocol.json').read_text());cases=nativep['cases'];names=set(nativep['greedy_unique_case_names']);unique=[x for x in cases if x['name'] in names];f5base=json.loads((R/'F5-visible-v341-audit.json').read_text());results=[]
 for seed in (17,29):
  parent=json.loads((R/f'solo-expansion-v340-expanded-{seed}.json').read_text());archive=e.A/parent['archive'];assert e.c.t.b.t.role.sha(archive)==parent['archive_sha256']
  with tarfile.open(archive) as tar:state=load(tar.extractfile('model.safetensors').read())
  for arm,weight in [('control',0.),('retain',1.)]:
   label=f'{arm}-{seed}';rp=R/f'retain-vocal-v342-{label}.json'
   if rp.exists():
    r=json.loads(rp.read_text());assert r['protocol_sha256']==ph;results.append(r);continue
   model=make(vocab,state);initial=C/f'seed{seed}-initial.safetensors'
   if not initial.exists():save_file({k:v.contiguous() for k,v in model.state_dict().items()},str(initial))
   else:assert all(torch.equal(v,load_file(str(initial))[k]) for k,v in model.state_dict().items())
   def save(m,o,step,losses,kls,anchor_counts):
    save_file({k:v.contiguous() for k,v in m.state_dict().items()},str(C/f'{label}-{step}.safetensors'));torch.save(dict(optimizer=o.state_dict(),rng=torch.get_rng_state(),step=step,losses=losses,kls=kls,anchor_counts=anchor_counts),C/f'{label}-{step}-optimizer.pt');print('TRAIN',label,step,losses[-1],kls[-1],flush=True)
   opt,trace=train_run(model,tensors,batches[str(seed)],seed,weight,caches[seed],teacher_index,callback=save)
   source=e.source_scores(model,records,tensors,old_count);n=e.native(model,vocab,cases,unique,A/f'{label}-native.json.gz');f5=f5_native(model,vocab,A/f'{label}-F5.json.gz')
   failures=e.compare(source,n,parent['source'],parent['native'])['failures']
   for d in ('old','new'):
    a=source['old_TRAIN'][d]
    if a['repeat_exit']['correct']/a['repeat_exit']['n']<.7:failures.append(d+'/TRAINexit_below70pct')
    if a['repeat_continue']['correct']/a['repeat_continue']['n']<.9:failures.append(d+'/TRAINcontinue_below90pct')
    if a['background']['correct']<parent['source']['old_TRAIN'][d]['background']['correct']:failures.append(d+'/TRAINbackground')
   before_solo=parent['source']['solo_TRAIN_L16'];after_solo=source['solo_TRAIN_L16']
   if sum(x['correct'] for x in after_solo.values())<sum(x['correct'] for x in before_solo.values()):failures.append('soloTRAINaccuracy')
   before_f5=next(x for x in f5base['results'] if x['label']==f'expanded-{seed}-final')['summaries']
   for policy in ('sample','greedy'):
    for key in ('visible_same8','visible_same24'):
     if f5['summaries'][policy][key]>before_f5[policy][key]:failures.append('F5/'+policy+'/'+key)
   w=C/f'{label}-{STEPS}.safetensors';o=C/f'{label}-{STEPS}-optimizer.pt';backup=A/f'{label}-initial-model-optimizer.tar.gz'
   with tarfile.open(backup,'w:gz') as tar:tar.add(initial,arcname='initial.safetensors');tar.add(w,arcname='model.safetensors');tar.add(o,arcname='optimizer.pt')
   r=dict(label=label,seed=seed,arm=arm,weight=weight,protocol_sha256=ph,updates=STEPS,**trace,source=source,native=n,F5=f5,failures=failures,passes_retention=not failures,
    archive=backup.name,archive_sha256=e.c.t.b.t.role.sha(backup),initial_sha256=e.c.t.b.t.role.sha(initial),weights_sha256=e.c.t.b.t.role.sha(w),optimizer_sha256=e.c.t.b.t.role.sha(o),independent_replay_pending=True,installed=False)
   e.c.t.b.t.role.write(rp,r);results.append(r);print('DONE',label,'GENUINE',source['development']['old']['16']['cohorts']['repeat_continue']['correct'],'FAIL',failures,flush=True)
 comparisons=[]
 for seed in (17,29):
  a=next(r for r in results if r['seed']==seed and r['arm']=='control');b=next(r for r in results if r['seed']==seed and r['arm']=='retain');parent=json.loads((R/f'solo-expansion-v340-expanded-{seed}.json').read_text());g=lambda s:s['development']['old']['16']['cohorts']['repeat_continue']['correct']
  comparisons.append(dict(seed=seed,retain_vs_control=e.compare(b['source'],b['native'],a['source'],a['native']),genuine_gain_atleast8=b['source']['development']['old']['16']['cohorts']['repeat_continue']['correct']>=max(g(a['source']),g(parent['source']))+8))
 e.c.t.b.t.role.write(R/'retain-vocal-v342-training.json',dict(complete=True,actual_candidate_updates=2304,independent_replay_pending=True,results=[dict(label=r['label'],report=f"retain-vocal-v342-{r['label']}.json") for r in results],comparisons=comparisons,installed=False,musicality_verified=False))
if __name__=='__main__':main()
