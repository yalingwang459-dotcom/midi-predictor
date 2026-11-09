#!/usr/bin/env python3
"""Warm function-preserving width comparison, same frozen data/loss/decoder."""
import gzip,hashlib,importlib.util,io,json,sys,time
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import save_file,save,load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.wider_register_model import warm,WiderRegisterModel
from training.register_written_attack import batch,evaluate,rollout
from training.fixed_size_batches import full_batches
from training.relative_written_attack import masked_heads
from training.attack_rollout_diagnostics import diagnose

def sha(b):return hashlib.sha256(b).hexdigest()
def setup():
 spec=importlib.util.spec_from_file_location('v106',ROOT/'scripts/train-horn-expansion-v106.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m.setup()
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);_,_,rows,old,val,new,views,timings,states,roster,durations,waits,source=setup();prior=json.loads((ROOT/'training/reports/horn-expansion-v106-training.json').read_text());p=prior['protocol'];parents=[x for x in prior['results'] if x['variant']=='expanded'];dv={v:i for i,v in enumerate(durations)};wv={v:i for i,v in enumerate(waits)};run=ROOT/'training/research-archives/gru-width-v111';run.mkdir(exist_ok=False);initials={};preflight=[]
 # Check BOTH seeds/widths before any training. Widening introduces no prediction correction.
 for arm in parents:
  seed=arm['seed'];parent=arm['learning_curve'][-1];path=ROOT/parent['weight_path'];assert sha(path.read_bytes())==parent['weight_sha256'];state=load_file(str(path));initials[seed]=state
  for width in [48,128]:
   model=warm(state,len(durations),len(waits),width,seed);metrics=evaluate(model,rows,val,views,dv,wv);assert all(metrics[k]==parent['validation'][k] for k in metrics if k!='sum_head_nll');assert abs(metrics['sum_head_nll']-parent['validation']['sum_head_nll'])<1e-5;cases=[dict(roster_index=k,**rollout(model,rows[i],timings[i],states[i],durations,waits,True)) for k,i in enumerate(roster)];assert cases==parent['rollouts'];file=ROOT/f'training/weights/research/gru-width-v111-width{width}-seed{seed}-initial.safetensors';save_file(model.state_dict(),str(file));preflight.append(dict(seed=seed,width=width,validation=metrics,rollouts=cases,initial_hash=sha(save(model.state_dict())),weight_path=str(file.relative_to(ROOT)),weight_sha256=sha(file.read_bytes())));print('PREFLIGHT',seed,width,'exact predictions',flush=True)
 protocol={k:p[k] for k in ['data_sha256','new_record_sha256','source_hashes','source_record_sha256','source_notation_sha256','old_training_work_groups','validation_work_groups','new_collection_group','roster','durations','waits','replay','input','source_rights']};protocol.update(experiment='v111 GRU width48vs128, retained common parent function at initialization',widths=[48,128],seeds=[17,29],parameters={'48':29675,'128':102475},trial_checkpoints=[0,256,512],added_updates_per_arm=512,loss='pitch CE + .3 role CE + .3 duration CE + .3 wait CE in both arms',optimizer='Fresh independent AdamW per arm, lr .001, decay .01, gradient clip1. Parent optimizer moments deliberately reset in BOTH arms.',initialization='Copy48old units in each of three GRU gates. Zero extra-unit-to-old-unit recurrent columns and new output columns; new units retain seeded standard initialization. Original state remains separate. Widened function agrees within float tolerance and all heldout/rollout decisions must exactly match before any training.',data_schedule='Same64old+64new exact-size batches in both widths. Verify first512source batches against v106, then continue512. Trial optimizer counters0..512 differ from source-stream counters512..1024.',decoder='Unchanged independent raw argmax and original physical MIDI bounds only, no output rules or reranking',selection='Both seeds and all fixed milestones; no selected seed/checkpoint. No Mac latency or aesthetic certification.',motivation='v110 count baseline has stronger top1 source match but worse likelihood and looping; this motivates a capacity hypothesis, not proof that width is the cause.',warm_starts=[dict(seed=a['seed'],**{k:a['learning_curve'][-1][k] for k in ['weight_path','weight_sha256']}) for a in parents]);(ROOT/'training/reports/gru-width-v111-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');(ROOT/'training/reports/gru-width-v111-preflight.json').write_text(json.dumps(dict(all_checks_passed=True,models=preflight),indent=2)+'\n');results=[];started=time.time()
 for arm in parents:
  seed=arm['seed'];parent=arm['learning_curve'][-1];stream=list(zip(full_batches(old,seed,1024,64),full_batches(new,seed+100000,1024,64)))
  for width in [48,128]:
   model=warm(initials[seed],len(durations),len(waits),width,seed);initial=next(x for x in preflight if x['seed']==seed and x['width']==width);assert sha(save(model.state_dict()))==initial['initial_hash'];opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01);curve=[dict(initial,updates=0,baseline=True)];logs=[];md=hashlib.sha256();sd=hashlib.sha256()
   for stream_step,((_,a),(_,b)) in enumerate(stream,1):
    md.update(json.dumps(a,separators=(',',':')).encode()+b'\n');sd.update(json.dumps(b,separators=(',',':')).encode()+b'\n')
    if stream_step<=512:
     if stream_step==512:assert md.hexdigest()==parent['main_schedule_sha256'] and sd.hexdigest()==parent['supplement_schedule_sha256']
     continue
    step=stream_step-512;model.train();x,n,y,anchors=batch(rows,a+b,views,dv,wv);heads=masked_heads(model,x,n,anchors,'relative');loss=sum((1 if j==0 else .3)*F.cross_entropy(z,y[:,j]) for j,z in enumerate(heads));assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
    if step%128==0:logs.append(dict(updates=step,loss=float(loss.detach())));print(seed,width,logs[-1],flush=True)
    if step in [256,512]:
     tr=evaluate(model,rows,old,views,dv,wv);nr=evaluate(model,rows,new,views,dv,wv);va=evaluate(model,rows,val,views,dv,wv);cases=[dict(roster_index=k,**rollout(model,rows[i],timings[i],states[i],durations,waits,True)) for k,i in enumerate(roster)];file=ROOT/f'training/weights/research/gru-width-v111-width{width}-seed{seed}-step{step}.safetensors';save_file(model.state_dict(),str(file));buf=io.BytesIO();torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),seed=seed,width=width,trial_updates=step,source_stream_updates=stream_step,protocol=protocol),buf);archive=run/f'width{width}-seed{seed}-step{step}-resume.pt.gz';archive.write_bytes(gzip.compress(buf.getvalue(),mtime=0));curve.append(dict(updates=step,source_stream_updates=stream_step,baseline=False,train_old=tr,train_new=nr,validation=va,rollouts=cases,weight_path=str(file.relative_to(ROOT)),weight_sha256=sha(file.read_bytes()),resume_archive=str(archive.relative_to(ROOT)),resume_uncompressed_sha256=sha(buf.getvalue()),main_schedule_sha256=md.hexdigest(),supplement_schedule_sha256=sd.hexdigest()));print('MILESTONE',seed,width,step,'validation',va['pitch_accuracy'],'same24',sum(c['same24'] for c in cases),flush=True)
   results.append(dict(seed=seed,width=width,loss_log=logs,learning_curve=curve,main_schedule_sha256=md.hexdigest(),supplement_schedule_sha256=sd.hexdigest()));out=dict(protocol=protocol,results=results,complete=len(results)==4,new_optimizer_updates=512*len(results),seconds=time.time()-started,music_quality_verified=False,installed=False,decision='RESEARCH_ONLY_NO_AUTOMATIC_PROMOTION');(ROOT/'training/reports/gru-width-v111-training.json').write_text(json.dumps(out,indent=2)+'\n')
 print('COMPLETE',flush=True)
if __name__=='__main__':main()
