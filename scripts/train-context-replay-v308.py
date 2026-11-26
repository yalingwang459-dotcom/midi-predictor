"""Matched old-replay curriculum; unfreeze GRU with frozen-head note likelihood retention."""
import contextlib,copy,gzip,hashlib,importlib.util,io,json,random,sys,time
from pathlib import Path
import torch,numpy as np
from safetensors.torch import load_file,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('prior',ROOT/'scripts/train-replay-mixture-v306.py');prior=importlib.util.module_from_spec(s);s.loader.exec_module(prior)
from training.notochord_packed_context import observed_events,teacher_components
from training.studio_task_learning import flags
CACHE=Path('/workspace/pretrained-model-cache/notochord-v282/v308')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class Sources:
 def __init__(self):
  self.paths=dict(new=ROOT/'training/research-archives/instrument-adaptation-v297/source-rows.json.gz',old=ROOT/'training/research-archives/notochord-v286/prospective-adaptation-rows.json.gz');self.rows={k:json.loads(gzip.decompress(p.read_bytes())) for k,p in self.paths.items()}
 def batch(self,specs):
  rows=[self.rows[d][i] for d,i,l in specs];ev=[observed_events(row,l) for row,(_,_,l) in zip(rows,specs)];ons=[row['events'][row['target_event_index']] for row in rows];offs=[row['events'][row['target_event_index']+1] for row in rows];return ev,ons,offs
 def training_specs(self,draw):
  out=[('new',i,l) for i,l in zip(draw['common_new'],draw['length_common'])]+[('old',i,l) for i,l in zip(draw['other'],draw['length_other'])];assert all(self.rows[d][i].get('domain',self.rows[d][i].get('split'))==('train_Torinesi' if d=='new' else 'train') for d,i,l in out);return out

def set_trainable(m,arm):
 for name,p in m.named_parameters():p.requires_grad_(name.startswith('projections.1.') or (arm=='context_replay' and name.startswith('rnn.')))
 head=list(m.projection('p').parameters());rnn=list(m.rnn.parameters()) if arm=='context_replay' else []
 groups=[dict(params=head,lr=1e-4)]
 if rnn:groups.append(dict(params=rnn,lr=1e-5))
 return torch.optim.AdamW(groups),head+rnn

def snapshots(m,opt,arm,seed,step,losses,components,protocol_sha):
 stem=CACHE/f'{arm}-{seed}-step{step:03}';delta=Path(str(stem)+'-delta.safetensors');state=Path(str(stem)+'-optimizer.pt');meta=Path(str(stem)+'.json');tmp=Path(str(delta)+'.tmp');save_file({n:p.detach().contiguous() for n,p in m.named_parameters() if p.requires_grad},str(tmp));tmp.replace(delta);tmp=Path(str(state)+'.tmp');torch.save(dict(optimizer=opt.state_dict(),step=step,next_draw_index=step,torch_rng=torch.get_rng_state(),losses=losses,components=components,protocol_sha256=protocol_sha),tmp);tmp.replace(state);info=dict(step=step,delta=str(delta),delta_sha256=sha(delta),optimizer=str(state),optimizer_sha256=sha(state),protocol_sha256=protocol_sha);tmp=Path(str(meta)+'.tmp');tmp.write_text(json.dumps(info,indent=2)+'\n');tmp.replace(meta);return info

def restore(m,opt,info,protocol_sha):
 assert info['protocol_sha256']==protocol_sha and sha(Path(info['delta']))==info['delta_sha256'] and sha(Path(info['optimizer']))==info['optimizer_sha256'];patch=load_file(info['delta']);state=m.state_dict();assert set(patch)<=set(state);state.update(patch);m.load_state_dict(state,strict=True);saved=torch.load(info['optimizer'],map_location='cpu',weights_only=True);assert saved['protocol_sha256']==protocol_sha;opt.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['torch_rng']);return saved

def summarize_queries(logits,targets,records,aux):
 lp=logits.log_softmax(-1);pred=lp.argmax(-1);out=dict(n=len(records),correct=int((pred==targets).sum()),mean_nll=float(-lp[torch.arange(len(records)),targets].mean()),source_fullhistory_cohorts=[])
 for kind in ('background','repeat_continue','repeat_exit'):
  ids=[i for i,r in enumerate(records) if r['kind']==kind]
  if ids:out['source_fullhistory_cohorts'].append(dict(kind=kind,n=len(ids),correct=int((pred[ids]==targets[ids]).sum()),wrong_same=sum(int(pred[i])==records[i]['previous'] for i in ids) if kind=='repeat_exit' else None))
 if aux is not None:out['teacher_auxiliary_nll']={k:float(v.mean()) for k,v in aux.items()}
 return out

def live_evaluate(m,sources,data):
 out={'native128':{},'legacy129':{}}
 with torch.inference_mode():
  for domain,d in data.items():
   for metric in out.values():metric[domain]={}
   for length in (1,2,3,4,8,16):
    records=[r for r in d['records'] if r['requested_length']==length and (domain=='vocal' or r['split']=='development_Rieding')];specs=[('old' if domain=='vocal' else 'new',r['row'],length) for r in records];all_logits=[];targets=[];aux={k:[] for k in ('velocity_nll','onset_nll','duration_nll')}
    for start in range(0,len(specs),128):
     ev,ons,offs=sources.batch(specs[start:start+128]);c=teacher_components(m,ev,ons,offs);all_logits.append(c['logits']);targets.extend(e['pitch'] for e in ons)
     for k in aux:aux[k].append(c[k])
    logits=torch.cat(all_logits);target=torch.tensor(targets);a={k:torch.cat(v) for k,v in aux.items()};out['native128'][domain][str(length)]=summarize_queries(logits[:,:128],target,records,a);out['legacy129'][domain][str(length)]=summarize_queries(logits,target,records,None)
 return out

def cached_evaluate(head,data,parent_aux):
 out={'native128':{},'legacy129':{}}
 with torch.inference_mode():
  for domain,d in data.items():
   logits=head(d['features'])
   for metric in out.values():metric[domain]={}
   for length in (1,2,3,4,8,16):
    ids=[i for i,r in enumerate(d['records']) if r['requested_length']==length and (domain=='vocal' or r['split']=='development_Rieding')];records=[d['records'][i] for i in ids];target=d['targets'][ids];out['native128'][domain][str(length)]=summarize_queries(logits[ids,:128],target,records,None);out['native128'][domain][str(length)]['teacher_auxiliary_nll']=copy.deepcopy(parent_aux['native128'][domain][str(length)]['teacher_auxiliary_nll']);out['legacy129'][domain][str(length)]=summarize_queries(logits[ids],target,records,None)
 return out

def native(m,cases,core):
 torch.set_num_threads(1);cons=core.EventConstraints(note_on_map={1:set(range(128))},note_off_map={1:set(range(128))},max_polyphony=1);records=[]
 with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
  for c in cases:
   m.reset()
   for e in c['events']:m.feed(**e)
   torch.manual_seed(c['seed']);np.random.seed(c['seed']);random.seed(c['seed']);pairs=[];error=None
   try:
    for _ in range(24):
     on=m.sample(cons=cons,order='ipvt',predict_end=True).as_dict();m.feed(**on);off=m.sample(cons=cons,order='ipvt',predict_end=True).as_dict();m.feed(**off);assert on['inst']==off['inst']==1 and on['pitch']==off['pitch'] and on['vel']>0 and off['vel']==0 and off['time']>0;pairs.append(dict(on=on,off=off))
   except Exception as ex:error=type(ex).__name__+': '+str(ex)
   records.append(dict(name=c['name'],suite=c['suite'],pairs=pairs,error=error,flags=flags([p['on']['pitch'] for p in pairs])))
 return records

def main():
 torch.use_deterministic_algorithms(True);CACHE.mkdir(exist_ok=True);smoke=json.loads((ROOT/'training/reports/packed-context-v307-verification.json').read_text());assert smoke['complete'];assert json.loads((ROOT/'training/reports/packed-context-v307-joint-verification.json').read_text())['complete'];threads=smoke['selected_training_threads'];torch.set_num_threads(threads);sources=Sources();data,old=prior.load_all();new=data['instrumental'];nl={(r['row'],r['requested_length']):i for i,r in enumerate(new['records'])};ol={(r['row'],r['requested_length']):i for i,r in enumerate(old['records'])};previous_path=ROOT/'training/reports/replay-mixture-v306-training.json';previous=json.loads(previous_path.read_text());trace={seed:next(d for d in previous['results'] if d['arm']=='old_replay' and d['seed']==seed)['row_draws'] for seed in (17,29)};cases,parent_native=prior.cases_and_parent();protocol=dict(date='2026-11-26',arms=['head_control','context_replay'],seeds=[17,29],updates_per_run=200,batch_size=48,head_lr=1e-4,recurrent_lr=1e-5,auxiliary_weight_per_component=.1,training_threads=threads,native_threads=1,trace_sha256=sha(previous_path),helper_sha256=sha(ROOT/'training/notochord_packed_context.py'),raw_sources={k:sha(p) for k,p in sources.paths.items()},source_features={k:v['feature_sha256'] for k,v in data.items()},old_train_features=old['feature_sha256'],design='Same originalparent/exactv306old-replayrowandlengthdraws:24new+24oldTRAIN. OnlytreatmentunfreezesGRUinadditiontopitchprojection. Embeddings,initialstates,h_projandotheroutputheadsremainfixed. Jointobjective pitchCE129+0.1eachvelocity/onset/durationteacherNLL; frozencontrolauxtermsconstantw.r.t.pitchheadomittedforcompute, mathematicallysameheadgradient. Noinferencegate/cap/reroll or newdata.',causality='PitchreadsstatebeforegoldOn. Velocity/onsetauxusethegoldpitch/velocityasearlierARfields;durationusesstateaftergoldOn. Primarypitchfuture-perturbationverified. Baseheadlikelihoodsnotnative-support-renormalized;sourceprimaryscoresmaskstartclass128,legacy129scoresalsoreportedforcomparability.',checkpoints='Atomicmodeldelta+optimizerandnexttraceindexevery50updates;resumeonlywithmatchingprotocol/hash. Fixedfinal200,nointermediateselection. Verifyall400controlupdatesandlast100eachcontextseedfromstep100snapshot.',acceptance='Bothcontextseedspreserve/improveold1/2/16sourcepitchandlongexit/genuinecontinue/backgroundvsparent/control;RiedinggeneralpredictionandteacherauxNLLnotregress;nativeSame8/AB8notregressonseparate80/30suites. Noautomaticmusicity/Studio/final/Lakh/commercialclearance.',installed=False)
 pp=ROOT/'training/reports/context-replay-v308-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol,'Frozen protocol changed'
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 psha=sha(pp);obj,_=prior.previous.prior.loader.safe_checkpoint();core=prior.previous.prior.loader.core_module();m=core.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval();parent_source=live_evaluate(m,sources,data);del m;results=[]
 for arm in protocol['arms']:
  for seed in protocol['seeds']:
   torch.set_num_threads(threads);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed);m=core.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval();opt,params=set_trainable(m,arm);losses=[];components=[];start_step=0;cp_infos=[]
   for step in (50,100,150,200):
    meta=CACHE/f'{arm}-{seed}-step{step:03}.json'
    if meta.exists():cp_infos.append(json.loads(meta.read_text()))
   if cp_infos:
    saved=restore(m,opt,cp_infos[-1],psha);start_step=saved['step'];losses=saved['losses'];components=saved['components']
   for step in range(start_step,200):
    draw=trace[seed][step];specs=sources.training_specs(draw);target=torch.tensor([sources.rows[d][i]['events'][sources.rows[d][i]['target_event_index']]['pitch'] for d,i,l in specs]);opt.zero_grad(set_to_none=True)
    if arm=='head_control':
     x=torch.stack([(new if d=='new' else old)['features'][(nl if d=='new' else ol)[i,l]] for d,i,l in specs]);ce=torch.nn.functional.cross_entropy(m.projection('p')(x),target);loss=ce;parts=dict(pitch_ce=float(ce.detach()),auxiliary_constants_omitted=True)
    else:
     ev,ons,offs=sources.batch(specs);c=teacher_components(m,ev,ons,offs);ce=torch.nn.functional.cross_entropy(c['logits'],target);loss=ce+.1*sum(c[k].mean() for k in ('velocity_nll','onset_nll','duration_nll'));parts=dict(pitch_ce=float(ce.detach()),**{k:float(c[k].detach().mean()) for k in ('velocity_nll','onset_nll','duration_nll')})
    assert torch.isfinite(loss);loss.backward();rgrad=sum(float(p.grad.square().sum()) for p in m.rnn.parameters() if p.grad is not None);assert arm=='head_control' or rgrad>0;norm=torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True);opt.step();losses.append(float(loss.detach()));components.append(dict(**parts,rnn_gradient_squared=rgrad,global_gradient_norm=float(norm)))
    if (step+1)%10==0:print('UPDATE',arm,seed,step+1,losses[-1],flush=True)
    if (step+1)%50==0:cp_infos.append(snapshots(m,opt,arm,seed,step+1,losses,components,psha))
   changed=[n for n,p in m.named_parameters() if not torch.equal(p,obj['model_state'][n])];assert changed and all(n.startswith('projections.1.') or (arm=='context_replay' and n.startswith('rnn.')) for n in changed);assert arm!='context_replay' or any(n.startswith('rnn.') for n in changed);metrics=cached_evaluate(m.projection('p'),data,parent_source) if arm=='head_control' else live_evaluate(m,sources,data);raw=native(m,cases,core);run=dict(arm=arm,seed=seed,updates=200,resumed_from_step=start_step,trainable_parameters=sum(p.numel() for p in params),changed_parameter_keys=changed,checkpoints=cp_infos,losses=losses,components=components,source=metrics,native=raw);results.append(run);(ROOT/f'training/reports/context-replay-v308-{arm}-{seed}.json').write_text(json.dumps(run,indent=2)+'\n');print('DONE',arm,seed,flush=True)
 out=dict(complete=True,optimizer_operations=800,context_updates=400,head_control_updates=400,discarded_smoke_updates=4,parent_source=parent_source,parent_native=parent_native,results=results,installed=False,music_quality_verified=False,checkpoint_scope='Externalatomicdeltas/optimizers, archivefinalweightsseparatelyafterverification;notfullworkspacebackup.')
 (ROOT/'training/reports/context-replay-v308-training.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
