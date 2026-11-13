#!/usr/bin/env python3
"""Resume BOTH representations/seeds with original optimizer and continued draws."""
import gzip,hashlib,io,json,sys,time
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.research_source_context_data import prepare,module
from training.causal_source_sequence import CausalSourceSequenceModel,source_interior_labels,source_query_loss
from training.causal_pitch_class_sequence import CausalPitchClassSequenceModel
from training.fixed_size_batches import full_batches
from training.genuine_context_suffix import half_short_requests,suffix_batch
from training.register_written_attack import rollout,evaluate
from training.relative_written_attack import masked_heads
from training.source_motion_categories import observed_motion
from training.observed_meter import vector

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def schedules(co,seed,updates=512):
 streams=[list(full_batches(co[name],seed+offset,updates,n)) for name,offset,n in [('old',0,32),('horn',100000,32),('complete',200000,16),('repeat',300000,16),('purcell',400000,16)]];extra=list(full_batches(co['added'],seed+500000,updates,16));short=list(full_batches([1,2,4,8,16,32],seed+800000,updates,64));result=[]
 for step in range(updates):
  a,b,c,d,e=[s[step][1] for s in streams];result.append(dict(ids=a+b+c+extra[step][1]+d+e,requests=half_short_requests(short[step][1])))
 return result

def retention(model,rows,views,ids,dv,wv):
 records=[];model.eval()
 with torch.no_grad():
  for start in range(0,len(ids),128):
   chunk=ids[start:start+128];x,n,y,a=suffix_batch(rows,chunk,views,[64]*len(chunk),dv,wv);heads=masked_heads(model,x,n,a,'relative');pred=torch.stack([h.argmax(-1) for h in heads],-1).tolist();records.extend(dict(index=i,target=t,predicted=p) for i,t,p in zip(chunk,y.tolist(),pred))
 same=[r for r in records if r['target'][0]==127];diff=[r for r in records if r['target'][0]!=127]
 return dict(n=len(records),true_repeat_positions=len(same),repeats_retained=sum(r['predicted'][0]==127 for r in same),true_exit_positions=len(diff),exits_classified_change=sum(r['predicted'][0]!=127 for r in diff),exits_exact_pitch=sum(r['predicted'][0]==r['target'][0] for r in diff),records=records)

def main():
 completed_path=ROOT/'training/reports/budget-continuation-v159-training.json';completed_protocol=ROOT/'training/reports/budget-continuation-v159-protocol.json'
 if completed_path.exists():
  existing=json.loads(completed_path.read_text())
  if existing.get('complete'):
   assert existing['protocol_sha256']==sha(completed_protocol)
   assert {(r['frame'],r['seed']) for r in existing['results']}=={(f,s) for f in ['wide256','octave12'] for s in [17,29]}
   for r in existing['results']:
    for point in r['checkpoints']:assert sha(ROOT/point['weight_path'])==point['weight_sha256']
   print('ALREADY COMPLETE: zero additional optimizer updates',flush=True);return
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);rows,views,co,nd,nw,hashes,source_hash=prepare();dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)};parents=[]
 for frame,path in [('wide256','training/reports/source-interior-v157-training.json'),('octave12','training/reports/pitch-class-v158-training.json')]:
  report=json.loads((ROOT/path).read_text());assert report['complete']
  for r in report['results']:
   if r['arm']=='source_interiors':
    point=r['checkpoints'][-1];assert point['updates']==256 and sha(ROOT/point['weight_path'])==point['weight_sha256'];parents.append(dict(frame=frame,seed=r['seed'],report_path=path,report_sha256=sha(ROOT/path),parent_checkpoint=point,resume_sha256=sha(ROOT/point['resume_archive'])))
 assert len(parents)==4;fr,rr,_,ft,fs=module('fresh159','scripts/evaluate-future-attacks-v113.py').prepare();train=set(co['old']+co['horn']+co['complete']+co['purcell']+co['added']);assert {rows[i]['split_group'] for i in train}.isdisjoint({rows[i]['split_group'] for i in co['validation']}|{r['split_group'] for r in fr});cold=json.loads((ROOT/'training/reports/work-contour-v139-cold-protocol.json').read_text())['pitches'];stats=module('stats159','scripts/train-vocal-expansion-v128.py').summary;long=[i for i in co['purcell'] if observed_motion(rows[i]['observed'])['equal_attacks']>=8];assert len(long)==6
 protocol=dict(date='2026-11-13',experiment='v159 fixed checkpoint256to512budget curve, both code frames/both seeds',parents=parents,start_updates=256,end_updates=512,checkpoints=[256,384,512],new_updates_per_model=256,new_updates_total=1024,source_hashes=hashes,source_candidate_sha256=source_hash,durations=nd,waits=nw,data_module_sha256=sha(ROOT/'training/research_source_context_data.py'),encoder_sha256=sha(ROOT/'training/causal_source_sequence.py'),octave_encoder_sha256=sha(ROOT/'training/causal_pitch_class_sequence.py'),change='Only additional optimization budget: restore original model/AdamW moments/step/RNG, preserve source/suffix stream with carried tails. No architecture/data/loss/LR change and no best-seed selection.',sampling_caveat='Preserve original five-block half-short mapping: split complete16+BWV1002added16 occupies third32block, so allnewBWV1002occurrences receive sparse-short requests, while complete16receive64. This is an inherited context-allocation limitation, not a new balanced-cohort test. Do not change it in this budget trial.',optimizer='Original memory_only AdamW state lr.001 decay.01 clip1 and same normalized source-interior CE; optimizer not reset.',evaluation='Cached256source/raw results retained; true-repeat/exit source curves at384/512; all30real and15cold96permodel at512, oldvalidation/newTRAINsource. Final512is fixed, not selected by reused tests.',installed=False,background_scheduler=False)
 pp=ROOT/'training/reports/budget-continuation-v159-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 ph=sha(pp);archive=ROOT/'training/research-archives/budget-continuation-v159';archive.mkdir(exist_ok=True);outpath=ROOT/'training/reports/budget-continuation-v159-training.json';report=json.loads(outpath.read_text()) if outpath.exists() else dict(protocol_sha256=ph,results=[],complete=False,optimizer_updates=0,installed=False,music_quality_verified=False);assert report['protocol_sha256']==ph;started=time.time()
 for p in parents:
  frame,seed=p['frame'],p['seed']
  if any(r['frame']==frame and r['seed']==seed for r in report['results']):continue
  schedule=schedules(co,seed);dig=hashlib.sha256()
  for entry in schedule[:256]:dig.update(json.dumps(entry,separators=(',',':')).encode()+b'\n')
  assert dig.hexdigest()==p['parent_checkpoint']['schedule_sha256'];prefix_digest=dig.hexdigest();saved_path=ROOT/p['parent_checkpoint']['resume_archive'];current=256
  for milestone in [384,512]:
   candidate=archive/f'{frame}-seed{seed}-step{milestone}-resume.pt.gz'
   if candidate.exists():saved_path=candidate;current=milestone
  saved=torch.load(io.BytesIO(gzip.decompress(saved_path.read_bytes())),weights_only=False);assert saved['updates']==current
  if current>256:assert saved['protocol_sha256']==ph
  else:assert saved['protocol']['source_hashes']==hashes and saved['protocol']['durations']==nd and saved['protocol']['waits']==nw
  model=(CausalSourceSequenceModel(len(nd),len(nw)) if frame=='wide256' else CausalPitchClassSequenceModel(len(nd),len(nw),12));model.load_state_dict(saved['model']);frozen={k:v.clone() for k,v in model.state_dict().items() if not k.startswith('memory_')}
  for name,param in model.named_parameters():param.requires_grad_(name.startswith('memory_'))
  opt=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=.001,weight_decay=.01);opt.load_state_dict(saved['optimizer']);assert opt.param_groups[0]['lr']==.001;torch.set_rng_state(saved['torch_rng']);query_count=saved.get('interior_queries_available',p['parent_checkpoint']['interior_queries_available']);checkpoints=[dict(p['parent_checkpoint'],origin='parent256')];logs=[]
  for entry in schedule[256:current]:dig.update(json.dumps(entry,separators=(',',':')).encode()+b'\n')
  if current>256:assert dig.hexdigest()==saved['schedule_sha256']
  for step in range(current,512):
   entry=schedule[step];ids,requests=entry['ids'],entry['requests'];model.train();x,n,y,anchor=suffix_batch(rows,ids,views,requests,dv,wv);tokens=[rows[i]['observed'][-q:] for i,q in zip(ids,requests)];interior,count=source_interior_labels(tokens,dv,wv);query_count+=count['supported_source_queries'];loss=source_query_loss(model.sequence_logits(x,n),x,n,y,interior,True);assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad],1);opt.step();dig.update(json.dumps(entry,separators=(',',':')).encode()+b'\n');absolute=step+1
   if absolute%64==0:logs.append(dict(updates=absolute,loss=float(loss.detach())));print('UPDATE',frame,seed,logs[-1],flush=True)
   if absolute in [384,512]:
    wp=ROOT/f'training/weights/research/budget-continuation-v159-{frame}-seed{seed}-step{absolute}.safetensors';
    if wp.exists():assert all(torch.equal(v,load_file(str(wp))[k]) for k,v in model.state_dict().items())
    else:
     temporary_weight=wp.with_suffix('.tmp.safetensors');save_file(model.state_dict(),str(temporary_weight),metadata=dict(architecture='causal-source-sequence-v157' if frame=='wide256' else 'causal-pitch-class-sequence-v158',frame=frame,training='budget-continuation-v159'));temporary_weight.replace(wp)
    buf=io.BytesIO();torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),updates=absolute,frame=frame,seed=seed,protocol_sha256=ph,schedule_sha256=dig.hexdigest(),interior_queries_available=query_count),buf);rp=archive/f'{frame}-seed{seed}-step{absolute}-resume.pt.gz';assert not rp.exists();temporary_resume=rp.with_suffix('.tmp');temporary_resume.write_bytes(gzip.compress(buf.getvalue(),mtime=0));temporary_resume.replace(rp);print('SAVED',frame,seed,absolute,flush=True)
  for milestone in [384,512]:
   rp=archive/f'{frame}-seed{seed}-step{milestone}-resume.pt.gz';cp=torch.load(io.BytesIO(gzip.decompress(rp.read_bytes())),weights_only=False);wp=ROOT/f'training/weights/research/budget-continuation-v159-{frame}-seed{seed}-step{milestone}.safetensors';checkpoints.append(dict(updates=milestone,weight_path=str(wp.relative_to(ROOT)),weight_sha256=sha(wp),resume_archive=str(rp.relative_to(ROOT)),resume_sha256=sha(rp),schedule_sha256=cp['schedule_sha256'],interior_queries_available=cp['interior_queries_available']))
  assert all(torch.equal(model.state_dict()[k],v) for k,v in frozen.items());model.eval();cases=[dict(roster_index=k,**rollout(model,fr[r['record_index']],ft[r['record_index']],fs[r['record_index']],nd,nw,True,96)) for k,r in enumerate(rr)];cc=[dict(start_pitch=pitch,**rollout(model,dict(observed=[dict(role='note',pitch=pitch,written_duration_quarters='1/2')]),[vector((4,4),'0')],dict(meter=(4,4),phase_quarters='0'),nd,nw,True,96)) for pitch in cold];curves=[]
  for cp in checkpoints:
   probe=(CausalSourceSequenceModel(len(nd),len(nw)) if frame=='wide256' else CausalPitchClassSequenceModel(len(nd),len(nw),12));probe.load_state_dict(load_file(str(ROOT/cp['weight_path'])));curves.append(dict(updates=cp['updates'],old_repeat_tail=retention(probe,rows,views,co['repeat'],dv,wv),purcell_long=retention(probe,rows,views,long,dv,wv)))
  result=dict(frame=frame,seed=seed,parent_report_sha256=p['report_sha256'],parent_prefix_schedule_sha256=prefix_digest,checkpoints=checkpoints,loss_logs=logs,source_curves=curves,cases96=cases,cold_cases96=cc,summary96=stats(cases),cold_summary96=stats(cc),old_validation=evaluate(model,rows,co['validation'],views,dv,wv),new_train_source=evaluate(model,rows,co['added'],views,dv,wv));report['results'].append(result);report.update(complete=len(report['results'])==4,optimizer_updates=256*len(report['results']),seconds_this_invocation=time.time()-started,decision='RESEARCH_ONLY_NO_PROMOTION');outpath.write_text(json.dumps(report,indent=2)+'\n');print('FINAL',frame,seed,result['summary96'],'COLD',result['cold_summary96'],flush=True)
if __name__=='__main__':main()
