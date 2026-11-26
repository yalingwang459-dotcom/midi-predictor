"""Matched v320 rehearsal with transposed TRAIN repetition contexts/targets."""
import importlib.util,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('m',ROOT/'scripts/train-rehearsal-v320.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);s=m.s;prev=m.prev
from training.notochord_noteon_task_v317 import native
CACHE=Path('/workspace/pretrained-model-cache/notochord-v282/v322');ARM='transposed_rehearsal'

def load_aug():
 info=json.loads((ROOT/'training/reports/transposition-v321-features.json').read_text());assert info['complete'];path=Path(info['feature_file']);assert prev.sha(path)==info['feature_sha256'];p=json.loads((ROOT/'training/reports/transposition-v321-protocol.json').read_text());assert prev.sha(ROOT/'training/reports/transposition-v321-protocol.json')==info['protocol_sha256'];assert prev.sha(ROOT/'scripts/cache-transposition-v321.py')==p['implementation_sha256'] and prev.sha(ROOT/'training/notochord_noteon_task.py')==p['helper_sha256'];f=load_file(str(path));lookup={(i['domain'],i['row'],i['shift']):j for j,i in enumerate(p['items'])};assert len(lookup)==3052;return f,lookup

def batch(draw,shifts,datasets,lookups,aug,alookup):
 x,y=m.batch(draw,'repeat_rehearsal',datasets,lookups)
 for i,((d,row,length),shift) in enumerate(zip(draw['repeat_rehearsal'],shifts)):
  index=alookup[d,row,shift];x[24+i]=aug['features'][index];y[24+i]=aug['targets'][index]
 return x,y

def main():
 torch.use_deterministic_algorithms(True);torch.set_num_threads(4);sources,data,old,obj,core,datasets,lookups,pools=m.setup();aug,alookup=load_aug();draws=json.loads((ROOT/'training/reports/rehearsal-v320-draws.json').read_text());shifts={}
 for seed in (17,29):
  stream=prev.prior.Stream([-5,-3,-1,0,1,3,5],seed+322000);shifts[str(seed)]=[stream.draw(24) for _ in range(1000)]
 shiftfile=ROOT/'training/reports/transposition-v322-shifts.json'
 if shiftfile.exists():assert json.loads(shiftfile.read_text())==shifts
 else:shiftfile.write_text(json.dumps(shifts,separators=(',',':'))+'\n')
 protocol=dict(date='2026-11-26',seeds=[17,29],updates_per_seed=1000,actual_planned_new_candidate_updates=2000,reused_control_updates_not_new=2000,design='Samefreshparent/v320rehearsalrows,lengths,common24,old1anchors48,CE/KL,lr1e-4,AdamW/clip1. Onlyextra24TRAINrepeatedprefix/targetpitchestransposeasawhole. Nochangeinference, timing, velocity, dataworksplit, orcorpuspiececount.',shifts_sha256=prev.sha(shiftfile),draws_sha256=prev.sha(ROOT/'training/reports/rehearsal-v320-draws.json'),control_sha256=prev.sha(ROOT/'training/reports/rehearsal-v320-training.json'),feature_report_sha256=prev.sha(ROOT/'training/reports/transposition-v321-features.json'),implementation_sha256=prev.sha(Path(__file__)),helper_sha256=prev.sha(ROOT/'training/notochord_noteon_task_v317.py'),acceptance='Bothseedsretainmatchedparent1/2/16sourcecorrect/NLLandL16cohorts;Same8/alternating8notregressvsparentANDsame-seedv320rehearsalcontrolinseparate80/30suites;all110completevalidly. OriginalkeysDEVonly,fixedfinal1000,noselection/coefficientsearch. Same4descriptive,nopromotionfromnumericresultsonly.',checkpoints='Atomic200stephead+optimizer/RNG/traceindex. Reexecuteall2000updates andsource/nativechecks,archivefinalhead+optimizer.',installed=False)
 pp=ROOT/'training/reports/transposition-v322-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 CACHE.mkdir(exist_ok=True);prev.CACHE=CACHE;ph=prev.sha(pp);parent=core.Notochord(**obj['kw']['model']);parent.load_state_dict(obj['model_state'],strict=True);parent.eval();reference=json.loads((ROOT/'training/reports/rehearsal-v320-training.json').read_text());assert s.evaluate(parent.projection('p'),data)==reference['parent_source'];cases,_=prev.prior.cases_and_parent()
 with torch.inference_mode():teacher=parent.projection('p')(old['features'])[:,:128].log_softmax(-1).clone()
 teacher=teacher.clone();results=[]
 for seed in (17,29):
  torch.set_num_threads(4);torch.manual_seed(seed);model=core.Notochord(**obj['kw']['model']);model.load_state_dict(obj['model_state'],strict=True);model.eval();opt,params=prev.set_trainable(model,'head_control');losses=[];checkpoints=[];start=0
  for step in (200,400,600,800,1000):
   path=CACHE/f'{ARM}-{seed}-step{step:03}.json'
   if path.exists():checkpoints.append(json.loads(path.read_text()))
  if checkpoints:
   saved=prev.restore(model,opt,checkpoints[-1],ph);start=saved['step'];losses=saved['losses']
  for step in range(start,1000):
   draw=draws[str(seed)][step];x,y=batch(draw,shifts[str(seed)][step],datasets,lookups,aug,alookup);t=teacher[[lookups['old'][row,1] for row in draw['anchors']]];opt.zero_grad(set_to_none=True);loss=m.objective(model,x,y,t);loss.backward();torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True);opt.step();losses.append(float(loss.detach()))
   if (step+1)%100==0:print('TRAIN',seed,step+1,losses[-1],flush=True)
   if (step+1)%200==0:checkpoints.append(prev.snapshots(model,opt,ARM,seed,step+1,losses,[],ph))
  changed=[n for n,p in model.named_parameters() if not torch.equal(p,obj['model_state'][n])];assert changed and all(n.startswith('projections.1.') for n in changed);metrics=s.evaluate(model.projection('p'),data);generated=native(model,cases,core);run=dict(seed=seed,arm=ARM,updates=1000,resumed_from_step=start,losses=losses,checkpoints=checkpoints,changed_parameter_keys=changed,source=metrics,native=generated);results.append(run);(ROOT/f'training/reports/transposition-v322-{seed}.json').write_text(json.dumps(run,indent=2)+'\n');print('DONE',seed,flush=True)
 out=dict(complete=True,new_candidate_updates=2000,reused_control_updates_not_new=2000,parent_source=reference['parent_source'],parent_native=reference['parent_native'],results=results,installed=False,musicality_verified=False)
 (ROOT/'training/reports/transposition-v322-training.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
