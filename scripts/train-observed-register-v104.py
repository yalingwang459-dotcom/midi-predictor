#!/usr/bin/env python3
"""Observed absolute pitch vs zero channel, matched warm starts and optimizer state."""
import gzip,hashlib,importlib.util,io,json,sys,time
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import save_file,save
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training.register_written_attack import restore,extended_views,batch,evaluate,rollout
from training.relative_written_attack import masked_heads
from training.fixed_update_batches import fixed_batches


def sha(raw):return hashlib.sha256(raw).hexdigest()

def setup():
 spec=importlib.util.spec_from_file_location('v103',ROOT/'scripts/train-adjacent-intervals-v103.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 base,_,_,rows,train,val,views,timings,states,roster=module.setup()
 old=json.loads((ROOT/'training/reports/adjacent-intervals-v103-training.json').read_text());p=old['protocol']
 return base,old,p,rows,train,val,{v:extended_views(rows,views['adjacent'],v=='register') for v in ['zero','register']},timings,states,roster


def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 base,old,p,rows,train,val,views,timings,states,roster=setup();durations,waits=p['durations'],p['waits'];dv={v:i for i,v in enumerate(durations)};wv={v:i for i,v in enumerate(waits)}
 baselines=[r for r in old['results'] if r['variant']=='adjacent'];assert [b['seed'] for b in baselines]==[17,29]
 # Verify the source labels, clocks and roles are shared before any optimizer update.
 for start in range(0,len(rows),128):
  ids=list(range(start,min(len(rows),start+128)));a=batch(rows,ids,views['zero'],dv,wv);b=batch(rows,ids,views['register'],dv,wv)
  assert torch.equal(a[0][:,:,:8],b[0][:,:,:8]) and all(torch.equal(a[j],b[j]) for j in [1,2,3])
 run=ROOT/'training/research-archives/observed-register-v104';run.mkdir(exist_ok=False)
 protocol=dict(p);protocol.update(experiment='v104 learned observed register vs zero channel, from both v103 adjacent final checkpoints',variants=['zero','register'],resume_from_updates=1024,maximum_updates=1536,fixed_updates=1536,checkpoints=[1024,1280,1536],added_updates_per_model=512,parameters=29234,
  input='Adjacent interval, role, written duration, same five observed clock features, plus observed MIDI pitch/127 (silence zero) or matched all-zero channel.',
  initialization='Exact old tensors and AdamW moments; only input GRU matrix and its two moments receive a zero column. Each arm independently restores all tensors.',
  control='Same enlarged model/optimizer/schedule/decoder; only the observed register channel differs. No output correction, forced turn, repeat penalty or additional pitch mask.',
  limitations='Absolute register is learned only from the narrow source corpus; no transposition augmentation or instrument-conditioned range model in this trial. Reused held-out roster is a regression assay, not untouched generalization or aesthetic approval.',
  resumed_models=[dict(seed=b['seed'],**{k:b['learning_curve'][-1][k] for k in ['weight_path','weight_sha256','resume_archive','resume_uncompressed_sha256']}) for b in baselines])
 protocol.pop('reference_weight_sha256',None);protocol.pop('initial_state_sha256',None)
 (ROOT/'training/reports/observed-register-v104-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');results=[];started=time.time()
 for prior in baselines:
  seed=prior['seed'];baseline=prior['learning_curve'][-1];raw=gzip.decompress((ROOT/baseline['resume_archive']).read_bytes());assert sha(raw)==baseline['resume_uncompressed_sha256']
  initial_hash=None
  for variant in protocol['variants']:
   ck=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False);assert all(int(v['step'])==1024 for v in ck['optimizer']['state'].values());m,opt=restore(ck,len(durations),len(waits));torch.set_rng_state(ck['torch_rng']);h=sha(save(m.state_dict()));assert initial_hash is None or initial_hash==h;initial_hash=h
   assert sum(v.numel() for v in m.parameters())==29234
   tr=evaluate(m,rows,train,views[variant],dv,wv);va=evaluate(m,rows,val,views[variant],dv,wv)
   for current,previous in [(tr,baseline['train']),(va,baseline['validation'])]:
    assert all(abs(current[k]-previous[k])<1e-5 if isinstance(current[k],float) else current[k]==previous[k] for k in current)
   cases=[dict(roster_index=k,**rollout(m,rows[i],timings[i],states[i],durations,waits,variant=='register')) for k,i in enumerate(roster)];assert cases==baseline['rollouts']
   curve=[dict(updates=1024,train=tr,validation=va,rollouts=cases,baseline=True,initial_state_sha256=h,source_checkpoint=baseline['resume_archive'])];schedule=hashlib.sha256();logs=[]
   for step,(_,ids) in enumerate(fixed_batches(train,seed,1536,p['batch']),1):
    schedule.update(json.dumps(ids,separators=(',',':')).encode()+b'\n')
    if step<=1024:
     if step==1024:assert schedule.hexdigest()==baseline['schedule_sha256']
     continue
    m.train();x,n,y,anchors=batch(rows,ids,views[variant],dv,wv);heads=masked_heads(m,x,n,anchors,'relative');loss=sum((1 if j==0 else .3)*F.cross_entropy(head,y[:,j]) for j,head in enumerate(heads));assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    if step%128==0:logs.append(dict(updates=step,loss=float(loss.detach())));print(seed,variant,logs[-1],flush=True)
    if step in [1280,1536]:
     tr=evaluate(m,rows,train,views[variant],dv,wv);va=evaluate(m,rows,val,views[variant],dv,wv);cases=[dict(roster_index=k,**rollout(m,rows[i],timings[i],states[i],durations,waits,variant=='register')) for k,i in enumerate(roster)];file=ROOT/f'training/weights/research/observed-register-v104-{variant}-seed{seed}-step{step}.safetensors';save_file(m.state_dict(),str(file));buf=io.BytesIO();torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),seed=seed,variant=variant,updates=step,protocol=protocol),buf);checkpoint=run/f'{variant}-seed{seed}-step{step}-resume.pt.gz';checkpoint.write_bytes(gzip.compress(buf.getvalue(),mtime=0));curve.append(dict(updates=step,train=tr,validation=va,rollouts=cases,baseline=False,weight_path=str(file.relative_to(ROOT)),weight_sha256=sha(file.read_bytes()),resume_archive=str(checkpoint.relative_to(ROOT)),resume_uncompressed_sha256=sha(buf.getvalue()),schedule_sha256=schedule.hexdigest()));print('MILESTONE',seed,variant,step,'validation',va['pitch_accuracy'],'same24',sum(c['same24'] for c in cases),flush=True)
   results.append(dict(seed=seed,variant=variant,initial_state_sha256=initial_hash,parameters=29234,loss_log=logs,learning_curve=curve,schedule_sha256=schedule.hexdigest(),baseline_metrics_and_raw_trajectories_restored=True))
   report=dict(protocol=protocol,results=results,complete=len(results)==4,new_optimizer_updates=512*len(results),seconds=time.time()-started,music_quality_verified=False,installed=False,decision='RESEARCH_ONLY_NO_AUTOMATIC_PROMOTION');(ROOT/'training/reports/observed-register-v104-training.json').write_text(json.dumps(report,indent=2)+'\n')
 print('COMPLETE',flush=True)

if __name__=='__main__':main()
