"""Matched full-corpus rehearsal versus uniform control; no output repairs."""
import importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('s',ROOT/'scripts/train-noteon-task-v317.py');s=importlib.util.module_from_spec(sp);sp.loader.exec_module(s);prev=s.prev
from training.notochord_noteon_task_v317 import native
CACHE=Path('/workspace/pretrained-model-cache/notochord-v282/v320')
ARMS=['uniform','repeat_rehearsal'];STEPS=1000

def setup():
 sources,data,old,unused,obj,core=s.load();datasets={'old':old,'new':data['instrumental']};lookups={d:{(r['row'],r['requested_length']):i for i,r in enumerate(v['records']) if d=='old' or r['split']=='train_Torinesi'} for d,v in datasets.items()};pools={d:{k:sorted({r['row'] for r in v['records'] if r['requested_length']==16 and (d=='old' or r['split']=='train_Torinesi') and (k=='all' or r['kind']==k)}) for k in ('all','repeat_exit','repeat_continue')} for d,v in datasets.items()};assert len(pools['old']['all'])==4774 and len(pools['new']['all'])==4541
 return sources,data,old,obj,core,datasets,lookups,pools

def trace(pools,seed):
 Stream=prev.prior.Stream;common={d:Stream(v['all'],seed+10*i) for i,(d,v) in enumerate(pools.items())};extra={d:Stream(v['all'],seed+100+10*i) for i,(d,v) in enumerate(pools.items())};repeat={d:{k:Stream(v[k],seed+1000+100*i+j) for j,k in enumerate(('repeat_exit','repeat_continue'))} for i,(d,v) in enumerate(pools.items())};lengths={d:Stream([1,2,3,4,8,16],seed+2000+10*i) for i,d in enumerate(pools)};anchor=Stream(pools['old']['all'],seed+3000);draws=[]
 for step in range(STEPS):
  c=[];u=[];r=[]
  for d in ('old','new'):
   c.extend([[d,row,l] for row,l in zip(common[d].draw(12),lengths[d].draw(12))]);u.extend([[d,row,16] for row in extra[d].draw(12)])
   for kind in ('repeat_exit','repeat_continue'):r.extend([[d,row,16] for row in repeat[d][kind].draw(6)])
  draws.append(dict(common=c,uniform=u,repeat_rehearsal=r,anchors=anchor.draw(48)))
 return draws

def batch(draw,arm,datasets,lookups):
 specs=draw['common']+draw[arm];assert len(specs)==48;x=torch.stack([datasets[d]['features'][lookups[d][row,l]] for d,row,l in specs]);y=torch.tensor([int(datasets[d]['targets'][lookups[d][row,l]]) for d,row,l in specs]);a=torch.stack([datasets['old']['features'][lookups['old'][row,1]] for row in draw['anchors']]);return torch.cat([x,a]),y

def objective(model,x,y,teacher):
 logits=model.projection('p')(x);ce=torch.nn.functional.cross_entropy(logits[:48],y);lp=logits[48:,:128].log_softmax(-1);kl=(teacher.exp()*(teacher-lp)).sum(-1).mean();return ce+kl

def main():
 torch.use_deterministic_algorithms(True);torch.set_num_threads(4);sources,data,old,obj,core,datasets,lookups,pools=setup();CACHE.mkdir(exist_ok=True);prev.CACHE=CACHE;draws={str(seed):trace(pools,seed) for seed in (17,29)};tp=ROOT/'training/reports/rehearsal-v320-draws.json'
 if tp.exists():assert json.loads(tp.read_text())==draws
 else:tp.write_text(json.dumps(draws,separators=(',',':'))+'\n')
 protocol=dict(date='2026-11-26',arms=ARMS,seeds=[17,29],updates=STEPS,supervised_batch=48,old1_soft_anchor_batch=48,lr=1e-4,kl_weight=1.,model='OriginalknownNoteOnparent;pitchheadonly,reader/timingfrozen. Samev317task,continuousfeedback/clock0/lastvelocitycopy;invalidrawtimingterminatescasewithoutrepair.',design='Common24uniformallTRAINpositions12/domain withbalanced1/2/3/4/8/16lengths. Extra24:uniform12/domain atlength16 OR6exits+6genuinecontinues/domain atlength16. Samecommon/anchortraceeachseed. All9315TRAINpositionseligible,notv31996subset. ClassesonlyselectTRAINsupervision,neverpredictioninput.',source_pools=pools,draws_sha256=prev.sha(tp),feature_report_sha256=prev.sha(ROOT/'training/reports/noteon-task-v316-features.json'),parent_control_sha256=prev.sha(ROOT/'training/reports/noteon-task-v317-parent.json'),helper_sha256=prev.sha(ROOT/'training/notochord_noteon_task_v317.py'),implementation_sha256=prev.sha(Path(__file__)),main_candidate_updates=4000,diagnostic_updates_separate='v3193000updateson96TRAINexamples,notcandidatequalityorfullcorpusupdates',acceptance='Bothrehearsalseedsretainmatchedparent1/2/16sourcecorrect/NLL andL16cohorts,noSame8/AB8regressvsparentANDsame-seeduniformcontrol,onprimary80/short30separately. All110nativecasesmustcompletevalidly. Fixedfinal1000,noDEVselection. Same4descriptive,noautomaticmusicality/latency/promotion.',verification='All4000headupdatesreplayexactly;source/native checks;finalhead+optimizerarchive. Diagnosticprobe96notdeployed.',installed=False)
 pp=ROOT/'training/reports/rehearsal-v320-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 ph=prev.sha(pp);parent=core.Notochord(**obj['kw']['model']);parent.load_state_dict(obj['model_state'],strict=True);parent.eval();parent_data=json.loads((ROOT/'training/reports/noteon-task-v317-parent.json').read_text());assert s.evaluate(parent.projection('p'),data)==parent_data['source'];cases,_=prev.prior.cases_and_parent()
 with torch.inference_mode():teacher=parent.projection('p')(old['features'])[:,:128].log_softmax(-1).clone()
 teacher=teacher.clone();results=[]
 for arm in ARMS:
  for seed in (17,29):
   torch.set_num_threads(4);torch.manual_seed(seed);model=core.Notochord(**obj['kw']['model']);model.load_state_dict(obj['model_state'],strict=True);model.eval();opt,params=prev.set_trainable(model,'head_control');losses=[];components=[];checkpoints=[];start=0
   for step in (200,400,600,800,1000):
    path=CACHE/f'{arm}-{seed}-step{step:03}.json'
    if path.exists():checkpoints.append(json.loads(path.read_text()))
   if checkpoints:
    saved=prev.restore(model,opt,checkpoints[-1],ph);start=saved['step'];losses=saved['losses'];components=saved['components']
   for step in range(start,STEPS):
    draw=draws[str(seed)][step];x,y=batch(draw,arm,datasets,lookups);t=teacher[[lookups['old'][row,1] for row in draw['anchors']]];opt.zero_grad(set_to_none=True);loss=objective(model,x,y,t);loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True);opt.step();losses.append(float(loss.detach()))
    if (step+1)%100==0:print('TRAIN',arm,seed,step+1,losses[-1],flush=True)
    if (step+1)%200==0:checkpoints.append(prev.snapshots(model,opt,arm,seed,step+1,losses,components,ph))
   changed=[n for n,p in model.named_parameters() if not torch.equal(p,obj['model_state'][n])];assert changed and all(n.startswith('projections.1.') for n in changed);metrics=s.evaluate(model.projection('p'),data);generated=native(model,cases,core);run=dict(arm=arm,seed=seed,updates=STEPS,resumed_from_step=start,losses=losses,changed_parameter_keys=changed,checkpoints=checkpoints,source=metrics,native=generated);results.append(run);(ROOT/f'training/reports/rehearsal-v320-{arm}-{seed}.json').write_text(json.dumps(run,indent=2)+'\n');print('DONE',arm,seed,flush=True)
 out=dict(complete=True,main_candidate_optimizer_updates=4000,parent_source=parent_data['source'],parent_native=parent_data['native'],results=results,installed=False,musicality_verified=False)
 (ROOT/'training/reports/rehearsal-v320-training.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
