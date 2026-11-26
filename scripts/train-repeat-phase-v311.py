"""Native-probability repeat-vs-exit auxiliary supervision; no decoding changes."""
import copy,importlib.util,json,sys,random
from pathlib import Path
import torch,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
s=importlib.util.spec_from_file_location('previous',ROOT/'scripts/train-context-replay-v308.py');prev=importlib.util.module_from_spec(s);s.loader.exec_module(prev)
from training.notochord_packed_context import teacher_components
CACHE=Path('/workspace/pretrained-model-cache/notochord-v282/v311')
ARM='repeat_phase_auxiliary'

def setup():
 torch.use_deterministic_algorithms(True);torch.set_num_threads(4)
 sources=prev.Sources();data,old=prev.prior.load_all();tracefile=ROOT/'training/reports/replay-mixture-v306-training.json';tr=json.loads(tracefile.read_text());draws={seed:next(x for x in tr['results'] if x['arm']=='old_replay' and x['seed']==seed)['row_draws'] for seed in (17,29)}
 obj,_=prev.prior.previous.prior.loader.safe_checkpoint();core=prev.prior.previous.prior.loader.core_module();model=core.Notochord(**obj['kw']['model']);model.load_state_dict(obj['model_state'],strict=True);model.eval()
 lookup={(r['row'],r['requested_length']):i for i,r in enumerate(old['records'])};ids=[i for i,r in enumerate(old['records']) if r['requested_length']==1];assert len(ids)==4774
 with torch.inference_mode():teacher=model.projection('p')(old['features'][ids])[:,:128].log_softmax(-1).clone()
 teacher=teacher.clone();teachers={old['records'][i]['row']:teacher[j] for j,i in enumerate(ids)}
 return sources,data,old,draws,obj,core,teachers

def phase_loss(logits,event_lists,on_events):
 ids=[];labels=[];previous=[]
 for i,(ev,on) in enumerate(zip(event_lists,on_events)):
  ps=[e['pitch'] for e in ev if e['vel']>0]
  if len(ps)>=3 and ps[-1]==ps[-2]==ps[-3]:ids.append(i);previous.append(ps[-1]);labels.append(int(on['pitch']!=ps[-1]))
 if not ids:return logits.sum()*0,dict(continues=0,exits=0)
 raw=logits[ids,:128];index=torch.tensor(previous);repeat=raw[torch.arange(len(ids)),index];others=raw.scatter(1,index[:,None],-torch.inf).logsumexp(-1);binary=torch.stack([repeat,others],dim=-1);target=torch.tensor(labels);per=torch.nn.functional.cross_entropy(binary,target,reduction='none')
 loss=sum(.5*per[target==label].mean() for label in (0,1) if bool((target==label).any()))
 return loss,dict(continues=labels.count(0),exits=labels.count(1))

def objective(model,sources,draw,teachers):
 specs=sources.training_specs(draw);ev,on,off=sources.batch(specs);parts=teacher_components(model,ev,on,off);targets=torch.tensor([e['pitch'] for e in on]);ce=torch.nn.functional.cross_entropy(parts['logits'],targets)
 ids=[i for i,(d,row,length) in enumerate(specs) if d=='old' and length==1];assert len(ids)==4
 teacher=torch.stack([teachers[specs[i][1]] for i in ids]);assert not teacher.requires_grad
 student=parts['logits'][ids,:128].log_softmax(-1);kl=(teacher.exp()*(teacher-student)).sum(-1).mean();phase,counts=phase_loss(parts['logits'],ev,on)
 loss=ce+.1*sum(parts[k].mean() for k in ('velocity_nll','onset_nll','duration_nll'))+kl+phase
 return loss,dict(pitch_ce=float(ce.detach()),parent_one_note_kl=float(kl.detach()),repeat_phase_loss=float(phase.detach()),phase_counts=counts,**{k:float(parts[k].detach().mean()) for k in ('velocity_nll','onset_nll','duration_nll')})

def validate_phase(sources,draws):
 totals=[]
 for seed in (17,29):
  count={0:0,1:0};n=0
  for draw in draws[seed]:
   specs=sources.training_specs(draw);ev,on,_=sources.batch(specs)
   for history,event,(d,row,length) in zip(ev,on,specs):
    ps=[e['pitch'] for e in history if e['vel']>0];run=0
    for p in reversed(ps):
     if p!=ps[-1]:break
     run+=1
    if run>=3:
     label=int(event['pitch']!=ps[-1]);assert sources.rows[d][row]['kind']==('repeat_exit' if label else 'repeat_continue');count[label]+=1
    n+=1
  assert n==9600;totals.append(dict(seed=seed,queries=n,continues=count[0],exits=count[1]))
 gen=torch.Generator().manual_seed(311);raw=torch.randn(4,129,generator=gen,dtype=torch.float64,requires_grad=True);ev=[[dict(pitch=60,vel=100)]*3 for _ in range(4)];on=[dict(pitch=p) for p in (60,64,60,65)];a,_=phase_loss(raw,ev,on);prob=raw[:,:128].softmax(-1)[:,60];b=.5*(-prob[[0,2]].log().mean())+.5*(-torch.log1p(-prob[[1,3]])).mean();ga=torch.autograd.grad(a,raw,retain_graph=True)[0];gb=torch.autograd.grad(b,raw)[0];assert abs(float(a.detach()-b.detach()))<1e-12 and float((ga-gb).abs().max())<1e-12
 short=[[dict(pitch=60,vel=100)]*2 for _ in range(4)];zero,counts=phase_loss(raw,short,on);gz=torch.autograd.grad(zero,raw)[0];assert float(zero)==0 and not bool(gz.any()) and counts==dict(continues=0,exits=0)
 return dict(complete=True,optimizer_updates=0,full_train_membership_checks=totals,aggregate_binary_ce_matches_probability_bce=True,loss_error=float(abs(a.detach()-b.detach())),gradient_error=float((ga-gb).abs().max()),short_history_phase_loss_and_gradient_zero=True)

def validate(model,sources,draws,teachers,old):
 # A no-update check: parent live output must match frozen observed-only teacher.
 from training.notochord_packed_context import pitch_logits
 selected=[]
 for seed in (17,29):
  for step in (0,99,199):
   selected.extend((row,1) for d,row,length in sources.training_specs(draws[seed][step]) if d=='old' and length==1)
 with torch.inference_mode():
  ev,_,_=sources.batch([('old',row,l) for row,l in selected]);actual=pitch_logits(model,ev)[:,:128].log_softmax(-1);expected=torch.stack([teachers[row] for row,l in selected]);diff=float((actual-expected).abs().max());assert diff<2e-5
  kl=float((expected.exp()*(expected-actual)).sum(-1).mean());assert abs(kl)<1e-6
 # Log-domain formula equals independently expressed probability-domain KL.
 t=expected[:4].double();shift=torch.linspace(-.3,.3,128,dtype=torch.float64);u=(actual[:4].double()+shift).log_softmax(-1);p=t.exp();a=(p*(t-u)).sum(-1).mean();b=torch.nn.functional.kl_div(u,p,reduction='batchmean');assert abs(float(a-b))<1e-12
 return dict(complete=True,optimizer_updates=0,teacher_train_only=True,parent_one_note_rows=4774,checked_live_views=len(selected),max_log_probability_error=diff,parent_self_kl=kl,kl_formula_error=float(abs(a-b)),future_labels_not_in_teacher=True)

def main():
 CACHE.mkdir(exist_ok=True);prev.CACHE=CACHE;sources,data,old,draws,obj,core,teachers=setup();prior_report=ROOT/'training/reports/retention-v309-training.json';prior=json.loads(prior_report.read_text());protocol=dict(date='2026-11-26',arm=ARM,phase_weight=1.,phase_definition='Onlyobservedlast3identical:binaryCE of existingnative128 probabilitymass samepitch vsallotherpitches. 0.5meancontinue+0.5meanexit;absentclasscontributeszero. Noaddedparameters, masksorrewritesatgeneration.',seeds=[17,29],updates_per_seed=200,batch_size=48,head_lr=1e-4,recurrent_lr=1e-5,training_threads=4,native_threads=1,old_one_note_kl_weight=1.,teacher_temperature=1.,teacher='Original parent native128 distribution, cached observed-only oldTRAIN length1. Four oldTRAIN length1 slots per matched48 batch. No development teacher or target lookahead.',design='Freshoriginalparent,exactv309TRAINdraws/CE129/KLold1/aux/optimizer/200updates. Onlyaddbalancedbinaryphaseauxiliary. No8xweightingfromv310. Frozenv309matchedcontrols400updatesreused,notnew. Twoadditional200stepruns,notv310resume. Noaugmenteddata/inferencechanges.',source_trace_sha256=prev.sha(ROOT/'training/reports/replay-mixture-v306-training.json'),control_sha256=prev.sha(prior_report),helper_sha256=prev.sha(ROOT/'training/notochord_packed_context.py'),implementation_sha256=prev.sha(Path(__file__)),sources_sha256={k:prev.sha(p) for k,p in sources.paths.items()},old_feature_sha256=old['feature_sha256'],acceptance='Bothseeds preserve old1/2/16correct/NLL andL16repeat/backgroundcohorts vsparent;Riedingcorrect/NLL/teacherauxNLL notregress. Nativeprimary80/short30 Same8/alternating8 notregress vsparent AND matchedv309control. ReportSame4descriptively. Fixedfinal200,noselection/coefficientsearch. Notmusicality/Mac/commercialacceptance.',recovery='Atomic50step parameter delta+optimizer snapshots. Independently replay final50steps per seed. Final weight deltas separately archived after verification.',installed=False)
 pp=ROOT/'training/reports/repeat-phase-v311-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 ph=prev.sha(pp);m=core.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval();verification=validate(m,sources,draws,teachers,old);verification['phase_preflight']=validate_phase(sources,draws);(ROOT/'training/reports/repeat-phase-v311-preflight.json').write_text(json.dumps(verification,indent=2)+'\n');del m;print('PREFLIGHT PASS',flush=True);results=[]
 cases,_=prev.prior.cases_and_parent()
 for seed in (17,29):
  torch.set_num_threads(4);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed);m=core.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval();opt,params=prev.set_trainable(m,'context_replay');checkpoints=[];losses=[];components=[];start=0
  for step in (50,100,150,200):
   meta=CACHE/f'{ARM}-{seed}-step{step:03}.json'
   if meta.exists():checkpoints.append(json.loads(meta.read_text()))
  if checkpoints:
   saved=prev.restore(m,opt,checkpoints[-1],ph);start=saved['step'];losses=saved['losses'];components=saved['components']
  for step in range(start,200):
   opt.zero_grad(set_to_none=True);loss,parts=objective(m,sources,draws[seed][step],teachers);assert torch.isfinite(loss);loss.backward();rgrad=sum(float(p.grad.square().sum()) for p in m.rnn.parameters() if p.grad is not None);assert rgrad>0;norm=torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True);opt.step();losses.append(float(loss.detach()));components.append(dict(**parts,rnn_gradient_squared=rgrad,global_gradient_norm=float(norm)))
   if (step+1)%10==0:print('UPDATE',seed,step+1,losses[-1],flush=True)
   if (step+1)%50==0:checkpoints.append(prev.snapshots(m,opt,ARM,seed,step+1,losses,components,ph))
  changed=[n for n,p in m.named_parameters() if not torch.equal(p,obj['model_state'][n])];assert any(n.startswith('rnn.') for n in changed) and all(n.startswith('rnn.') or n.startswith('projections.1.') for n in changed)
  source=prev.live_evaluate(m,sources,data);native=prev.native(m,cases,core);run=dict(arm=ARM,seed=seed,updates=200,resumed_from_step=start,losses=losses,components=components,changed_parameter_keys=changed,checkpoints=checkpoints,source=source,native=native);results.append(run);(ROOT/f'training/reports/repeat-phase-v311-{seed}.json').write_text(json.dumps(run,indent=2)+'\n');print('DONE',seed,flush=True)
 out=dict(complete=True,actual_main_updates=400,control_updates_reused_not_new=400,parent_source=prior['parent_source'],parent_native=prior['parent_native'],results=results,installed=False,music_quality_verified=False)
 (ROOT/'training/reports/repeat-phase-v311-training.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
