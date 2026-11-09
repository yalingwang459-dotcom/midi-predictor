#!/usr/bin/env python3
"""Matched learned joint pitch-duration logits versus separable event distribution."""
import gzip,hashlib,importlib.util,io,json,sys,time
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import save_file,save,load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.joint_pitch_duration import JointPitchDuration,restore,loss as joint_loss,evaluate,rollout
from training.register_written_attack import batch
from training.fixed_size_batches import full_batches
from training.relative_written_attack import masked_heads
from training.attack_rollout_diagnostics import diagnose

def sha(raw):return hashlib.sha256(raw).hexdigest()
def setup():
 spec=importlib.util.spec_from_file_location('v106',ROOT/'scripts/train-horn-expansion-v106.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m.setup()

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 _,_,rows,old,val,new,views,timings,states,roster,durations,waits,source=setup();prior=json.loads((ROOT/'training/reports/horn-expansion-v106-training.json').read_text());p=prior['protocol'];dv={v:i for i,v in enumerate(durations)};wv={v:i for i,v in enumerate(waits)};baselines=[a for a in prior['results'] if a['variant']=='expanded'];run=ROOT/'training/research-archives/joint-event-v109';run.mkdir(exist_ok=False)
 protocol={key:p[key] for key in ['data_sha256','new_record_sha256','source_hashes','source_record_sha256','source_notation_sha256','old_training_work_groups','validation_work_groups','new_collection_group','roster','durations','waits','replay','input','source_rights']}
 protocol.update(experiment='v109 jointly learned pitch-duration event vs separable matched control',seeds=[17,29],variants=['separable','coupled'],parameters=32203,core_parameters=29675,rank=8,resume_from_trial_updates=512,checkpoints=[512,768,1024],added_updates_per_arm=512,optimizer='Restore each v106 expanded optimizer independently for core parameters; add a fresh group for pitch/duration factors and zero-initialized context gate. Same lr .001/decay .01/clip1.',initialization='Both arms share identical factor tensors per seed, normal std1, and zero gate. Existing core logits and initial decoded events preserved. Separable interaction divides by sqrt(2rank), coupled by sqrt(rank), matching initial expected component variance.',scope='Both arms have identical active parameter shapes. Separable interaction is a sum of pitch-only and duration-only terms. Coupled interaction is their context-gated low-rank product. These are learned model logits, not a runtime correction or rule system.',loss='Pitch-duration joint negative log likelihood + .3 role CE + .3 wait CE in BOTH arms. At zero gate joint CE equals pitch CE + duration CE: duration weight1 instead of parent .3, changed identically in both arms. This is not a one-variable comparison with the unchanged parent.',decoder='One raw joint MAP pitch-duration pair; independent role/wait argmax. Physical MIDI0..127 bound mask only. No external reranker, repeat limit, future duration input, sampling or forced contour.',selection='All fixed checkpoints and both seeds retained; no best seed/milestone selection.',limitations='Narrow source repertoire, reused two-work prefix roster and small correlated seed sample; likelihood and structural counts do not establish musicality or Mac latency.',warm_starts=[dict(seed=a['seed'],**{k:a['learning_curve'][-1][k] for k in ['weight_path','weight_sha256','resume_archive','resume_uncompressed_sha256']}) for a in baselines])
 (ROOT/'training/reports/joint-event-v109-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');results=[];started=time.time()
 for baseline_arm in baselines:
  seed=baseline_arm['seed'];parent=baseline_arm['learning_curve'][-1];raw=gzip.decompress((ROOT/parent['resume_archive']).read_bytes());assert sha(raw)==parent['resume_uncompressed_sha256'];init_hash=None
  streams=list(zip(full_batches(old,seed,1024,64),full_batches(new,seed+100000,1024,64)))
  for mode in ['separable','coupled']:
   ck=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False);assert all(int(s['step'])==512 for s in ck['optimizer']['state'].values());m,opt=restore(ck,len(durations),len(waits),mode,seed);h=sha(save(m.state_dict()));assert init_hash is None or h==init_hash;init_hash=h;assert sum(v.numel() for v in m.parameters())==32203
   initial=evaluate(m,rows,val,views,dv,wv);assert all(initial[k]==parent['validation'][k] for k in ['n','pitch_accuracy','role_accuracy','duration_accuracy','wait_accuracy','joint_accuracy']);initial_cases=[dict(roster_index=k,**rollout(m,rows[i],timings[i],states[i],durations,waits)) for k,i in enumerate(roster)];assert initial_cases==parent['rollouts'];curve=[dict(parent,validation=initial,baseline=True)];logs=[];md=hashlib.sha256();sd=hashlib.sha256()
   for step,((_,a),(_,b)) in enumerate(streams,1):
    md.update(json.dumps(a,separators=(',',':')).encode()+b'\n');sd.update(json.dumps(b,separators=(',',':')).encode()+b'\n')
    if step<=512:
     if step==512:assert md.hexdigest()==parent['main_schedule_sha256'] and sd.hexdigest()==parent['supplement_schedule_sha256']
     continue
    m.train();x,n,y,anchors=batch(rows,a+b,views,dv,wv);loss=joint_loss(m,x,n,y,anchors);assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    if step%128==0:logs.append(dict(updates=step,loss=float(loss.detach())));print(seed,mode,logs[-1],flush=True)
    if step in [768,1024]:
     tr=evaluate(m,rows,old,views,dv,wv);nr=evaluate(m,rows,new,views,dv,wv);va=evaluate(m,rows,val,views,dv,wv);cases=[dict(roster_index=k,**rollout(m,rows[i],timings[i],states[i],durations,waits)) for k,i in enumerate(roster)];file=ROOT/f'training/weights/research/joint-event-v109-{mode}-seed{seed}-step{step}.safetensors';save_file(m.state_dict(),str(file));buf=io.BytesIO();torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),seed=seed,mode=mode,updates=step,protocol=protocol),buf);archive=run/f'{mode}-seed{seed}-step{step}-resume.pt.gz';archive.write_bytes(gzip.compress(buf.getvalue(),mtime=0));curve.append(dict(updates=step,baseline=False,train_old=tr,train_new=nr,validation=va,rollouts=cases,weight_path=str(file.relative_to(ROOT)),weight_sha256=sha(file.read_bytes()),resume_archive=str(archive.relative_to(ROOT)),resume_uncompressed_sha256=sha(buf.getvalue()),main_schedule_sha256=md.hexdigest(),supplement_schedule_sha256=sd.hexdigest()));print('MILESTONE',seed,mode,step,'validation',va['pitch_accuracy'],'same24',sum(c['same24'] for c in cases),flush=True)
   results.append(dict(seed=seed,mode=mode,initial_state_sha256=init_hash,baseline_exact=True,learning_curve=curve,loss_log=logs,main_schedule_sha256=md.hexdigest(),supplement_schedule_sha256=sd.hexdigest()));report=dict(protocol=protocol,results=results,complete=len(results)==4,new_optimizer_updates=512*len(results),seconds=time.time()-started,music_quality_verified=False,installed=False,decision='RESEARCH_ONLY_NO_AUTOMATIC_PROMOTION');(ROOT/'training/reports/joint-event-v109-training.json').write_text(json.dumps(report,indent=2)+'\n')
 print('COMPLETE',flush=True)

def verify():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);_,_,rows,old,val,new,views,timings,states,roster,durations,waits,source=setup();r=json.loads((ROOT/'training/reports/joint-event-v109-training.json').read_text());assert r['complete'] and r['new_optimizer_updates']==2048;summaries=[];replays=[];expected={}
 for seed in [17,29]:
  md=hashlib.sha256();sd=hashlib.sha256()
  for step,((_,a),(_,b)) in enumerate(zip(full_batches(old,seed,1024,64),full_batches(new,seed+100000,1024,64)),1):
   assert len(a)==len(b)==64;md.update(json.dumps(a,separators=(',',':')).encode()+b'\n');sd.update(json.dumps(b,separators=(',',':')).encode()+b'\n')
   if step in [768,1024]:expected[seed,step]=(md.hexdigest(),sd.hexdigest())
 for arm in r['results']:
  assert arm['baseline_exact']
  for point in arm['learning_curve']:
   ds=[diagnose(c['events']) for c in point['rollouts']];summary=dict(seed=arm['seed'],mode=arm['mode'],updates=512 if point['baseline'] else point['updates'],same24=sum(d['longest_same_pitch_run']>=24 for d in ds),persistent_cycles=sum(any(v['maximum_full_repetitions']*v['period_attacks']>=24 for v in d['pitch_cycles']) for d in ds),bound_cases=sum(d['physical_midi_bound_attacks']>0 for d in ds),unknown_stops=sum(c['stopped'] is not None for c in point['rollouts']),validation_pitch_accuracy=point['validation']['pitch_accuracy'],case_diagnostics=ds);summaries.append(summary);print({k:v for k,v in summary.items() if k!='case_diagnostics'},flush=True)
   if point['baseline']:continue
   file=ROOT/point['weight_path'];assert sha(file.read_bytes())==point['weight_sha256'];raw=gzip.decompress((ROOT/point['resume_archive']).read_bytes());assert sha(raw)==point['resume_uncompressed_sha256'];ck=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False);assert ck['seed']==arm['seed'] and ck['mode']==arm['mode'] and ck['updates']==point['updates'];assert expected[arm['seed'],point['updates']]==(point['main_schedule_sha256'],point['supplement_schedule_sha256']);weights=load_file(str(file));assert all(torch.equal(v,weights[k]) for k,v in ck['model'].items());state=ck['optimizer']['state'];assert all(int(state[i]['step'])==point['updates'] for i in ck['optimizer']['param_groups'][0]['params']);assert all(int(state[i]['step'])==point['updates']-512 for i in ck['optimizer']['param_groups'][1]['params']);model=JointPitchDuration(len(durations),len(waits),arm['mode']);model.load_state_dict(weights)
   summary['gate_weight_norm']=float(weights['gate.weight'].norm());summary['gate_bias_norm']=float(weights['gate.bias'].norm())
   with torch.no_grad():
    x,n,y,anchors=batch(rows,val[:128],views,{v:i for i,v in enumerate(durations)},{v:i for i,v in enumerate(waits)});joint,_,_=model.scores(x,n,anchors);logp=F.log_softmax(joint.flatten(1),-1).reshape(joint.shape);lp=torch.logsumexp(logp,2);ld=torch.logsumexp(logp,1);mi=(logp.exp()*(logp-lp[:,:,None]-ld[:,None,:])).sum((1,2));summary['mean_pitch_duration_mutual_information_nats_first128_validation']=float(mi.mean())
    if arm['mode']=='separable':assert float(mi.abs().max())<1e-5
   for k in [0,10,20]:
    i=roster[k];actual=rollout(model,rows[i],timings[i],states[i],durations,waits);assert all(actual[key]==point['rollouts'][k][key] for key in actual);replays.append(dict(seed=arm['seed'],mode=arm['mode'],updates=point['updates'],roster_index=k,exact=True))
 for seed in [17,29]:
  pair=[a for a in r['results'] if a['seed']==seed];assert pair[0]['initial_state_sha256']==pair[1]['initial_state_sha256'];assert pair[0]['main_schedule_sha256']==pair[1]['main_schedule_sha256'] and pair[0]['supplement_schedule_sha256']==pair[1]['supplement_schedule_sha256']
 out=dict(all_checks_passed=True,checkpoints_verified=8,saved_weight_raw_replays=replays,replay_count=len(replays),all_milestones=summaries,music_quality_verified=False,installed=False);(ROOT/'training/reports/joint-event-v109-verification.json').write_text(json.dumps(out,indent=2)+'\n');print('VERIFIED',len(replays),flush=True)
if __name__=='__main__':verify() if '--verify' in sys.argv else main()
