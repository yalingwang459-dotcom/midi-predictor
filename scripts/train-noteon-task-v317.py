"""Pitch-head learning for a causal known-velocity next-NoteOn task."""
import importlib.util,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('cache',ROOT/'scripts/cache-noteon-task-v316.py');cache=importlib.util.module_from_spec(sp);sp.loader.exec_module(cache);base=cache.base;prev=cache.prev
from training.notochord_noteon_task_v317 import native
ARM='known_noteon_head_v317'

def load():
 sources,data,old,draws,obj,core,teachers=base.setup();report=json.loads((ROOT/'training/reports/noteon-task-v316-features.json').read_text());assert report['complete'] and report['task_helper_sha256']==prev.sha(ROOT/'training/notochord_noteon_task.py');datasets={**data,'old_train':old}
 for name,d in datasets.items():
  info=report['datasets'][name];fp=Path(info['file']);assert prev.sha(fp)==info['feature_sha256'];f=load_file(str(fp));assert f['row_ids'].tolist()==[r['row'] for r in d['records']] and f['lengths'].tolist()==[r['requested_length'] for r in d['records']] and torch.equal(f['targets'],d['targets']);d['features']=f['features'];d['past_velocities']=f['past_velocities']
 return sources,data,old,draws,obj,core

def evaluate(head,data):
 out={'native128':{},'legacy129':{}}
 with torch.inference_mode():
  for domain,d in data.items():
   logits=head(d['features'])
   for mode in out:out[mode][domain]={}
   for length in (1,2,3,4,8,16):
    ids=[i for i,r in enumerate(d['records']) if r['requested_length']==length and (domain=='vocal' or r['split']=='development_Rieding')];records=[d['records'][i] for i in ids];target=d['targets'][ids]
    out['native128'][domain][str(length)]=prev.summarize_queries(logits[ids,:128],target,records,None);out['legacy129'][domain][str(length)]=prev.summarize_queries(logits[ids],target,records,None)
 return out

def batch(draw,data,old,nl,ol):
 specs=[('new',row,l) for row,l in zip(draw['common_new'],draw['length_common'])]+[('old',row,l) for row,l in zip(draw['other'],draw['length_other'])];ids=[(nl if d=='new' else ol)[row,l] for d,row,l in specs];x=torch.stack([(data['instrumental'] if d=='new' else old)['features'][i] for (d,row,l),i in zip(specs,ids)]);y=torch.tensor([int((data['instrumental'] if d=='new' else old)['targets'][i]) for (d,row,l),i in zip(specs,ids)]);anchor=[i for i,(d,row,l) in enumerate(specs) if d=='old' and l==1];assert len(anchor)==4;return x,y,anchor

def objective(head,x,y,anchor,teacher):
 logits=head(x);ce=torch.nn.functional.cross_entropy(logits,y);lp=logits[anchor,:128].log_softmax(-1);kl=(teacher.exp()*(teacher-lp)).sum(-1).mean();return ce+kl,dict(pitch_ce=float(ce.detach()),parent_old1_kl=float(kl.detach()))

def main():
 sources,data,old,draws,obj,core=load();preflight=ROOT/'training/reports/noteon-task-v316-preflight.json';assert json.loads(preflight.read_text())['complete'];cache.CACHE=Path('/workspace/pretrained-model-cache/notochord-v282/v317');cache.CACHE.mkdir(exist_ok=True);prev.CACHE=cache.CACHE;cases,_=prev.prior.cases_and_parent();protocol=dict(date='2026-11-26',task='NextNoteOn,velocitycopiedlastobservedattack,pitchpredicted,fullnativeOnOfftimingfromparent. Firstinputonset0,bothparent/candidates. Continuoushistoryfeedback,no16reset.',seeds=[17,29],updates_per_seed=200,batch_size=48,head_lr=1e-4,old1_kl_weight=1.,training_threads=4,native_threads=1,architecture='Sameoriginalparent;onlypitchprojectiontrained,reader/embeddings/h_proj/timingheadsremainfixed.No added parameters or inferencepitchcaps/rerolls.',data='Exactv309TRAINrow/lengthdraws24new24old,sourcepastvelocityonly. Olddevelopment/Riedingexcludedfromtraining.',preflight_sha256=prev.sha(preflight),feature_report_sha256=prev.sha(ROOT/'training/reports/noteon-task-v316-features.json'),helper_sha256=prev.sha(ROOT/'training/notochord_noteon_task_v317.py'),feature_helper_sha256=prev.sha(ROOT/'training/notochord_noteon_task.py'),unsupported_timing='Recordrawrejectedpairandterminatecase,neverclip/reroll. Incompletenativecasesfailqualification. v316abortedbeforeoptimizationonzeroduration;v317sameinputs/objectiveandgracefulauditrecording.',implementation_sha256=prev.sha(Path(__file__)),source_trace_sha256=prev.sha(ROOT/'training/reports/replay-mixture-v306-training.json'),acceptance='Bothseeds retain/improve matchedknownNoteOnparent source1/2/16correct/NLL/L16cohorts and primary80/short30 Same8/alternating8. Same4descriptive. KnownvelocitycopycontractdiffersfromearlierfreevelocityIPVT/IVPT;historicalnumbersnotweights-onlycontrols. Fixedfinal200,noselection.Nomusicality/latency/commercialacceptance.',optimizer_updates=400,checkpoints='Every50,independentlyreplayall400headupdates. Archivehead+optimizerfinalstates;parent/featuresoutsidearchive.',installed=False)
 pp=ROOT/'training/reports/noteon-task-v317-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 ph=prev.sha(pp);parent=core.Notochord(**obj['kw']['model']);parent.load_state_dict(obj['model_state'],strict=True);parent.eval();nl={(r['row'],r['requested_length']):i for i,r in enumerate(data['instrumental']['records'])};ol={(r['row'],r['requested_length']):i for i,r in enumerate(old['records'])}
 with torch.inference_mode():teacher_old=parent.projection('p')(old['features'])[:,:128].log_softmax(-1).clone()
 teacher_old=teacher_old.clone();parent_source=evaluate(parent.projection('p'),data);parent_native=native(parent,cases,core);(ROOT/'training/reports/noteon-task-v317-parent.json').write_text(json.dumps(dict(source=parent_source,native=parent_native),indent=2)+'\n');print('PARENT DONE',flush=True);results=[]
 for seed in (17,29):
  torch.set_num_threads(4);torch.manual_seed(seed);model=core.Notochord(**obj['kw']['model']);model.load_state_dict(obj['model_state'],strict=True);model.eval();opt,params=prev.set_trainable(model,'head_control');head=model.projection('p');losses=[];components=[];checkpoints=[];start=0
  for step in (50,100,150,200):
   path=cache.CACHE/f'{ARM}-{seed}-step{step:03}.json'
   if path.exists():checkpoints.append(json.loads(path.read_text()))
  if checkpoints:
   saved=prev.restore(model,opt,checkpoints[-1],ph);start=saved['step'];losses=saved['losses'];components=saved['components']
  for step in range(start,200):
   draw=draws[seed][step];x,y,anchor=batch(draw,data,old,nl,ol);tid=[ol[row,l] for row,l in zip(draw['other'],draw['length_other']) if l==1];teacher=teacher_old[tid];opt.zero_grad(set_to_none=True);loss,part=objective(head,x,y,anchor,teacher);loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True);opt.step();losses.append(float(loss.detach()));components.append(dict(**part,gradient_norm=float(norm)))
   if (step+1)%50==0:checkpoints.append(prev.snapshots(model,opt,ARM,seed,step+1,losses,components,ph));print('UPDATE',seed,step+1,flush=True)
  changed=[n for n,p in model.named_parameters() if not torch.equal(p,obj['model_state'][n])];assert changed and all(n.startswith('projections.1.') for n in changed);source=evaluate(head,data);raw=native(model,cases,core);run=dict(seed=seed,arm=ARM,updates=200,resumed_from_step=start,changed_parameter_keys=changed,losses=losses,components=components,checkpoints=checkpoints,source=source,native=raw);results.append(run);(ROOT/f'training/reports/noteon-task-v317-{seed}.json').write_text(json.dumps(run,indent=2)+'\n');print('DONE',seed,flush=True)
 out=dict(complete=True,actual_main_optimizer_updates=400,parent_source=parent_source,parent_native=parent_native,results=results,installed=False,musicality_verified=False)
 (ROOT/'training/reports/noteon-task-v317-training.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
