#!/usr/bin/env python3
"""Paired auxiliary real-source future-pitch learning, no inference repairs."""
import gzip,hashlib,importlib.util,io,json,sys,time
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file,save
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.future_attack_auxiliary import FutureAttackModel,targets,HORIZONS
from training.register_written_attack import RegisterWrittenModel,batch,evaluate,rollout
from training.relative_written_attack import masked_heads
from training.fixed_size_batches import full_batches
from training.attack_rollout_diagnostics import diagnose

def sha(b):return hashlib.sha256(b).hexdigest()
def setup():
 spec=importlib.util.spec_from_file_location('v106',ROOT/'scripts/train-horn-expansion-v106.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m.setup()
def stats(cases):
 ds=[diagnose(c['events']) for c in cases]
 return dict(same24=sum(d['longest_same_pitch_run']>=24 for d in ds),persistent_cycles=sum(any(p['maximum_full_repetitions']*p['period_attacks']>=24 for p in d['pitch_cycles']) for d in ds),bounds=sum(d['physical_midi_bound_attacks']>0 for d in ds),stops=sum(c['stopped'] is not None for c in cases))
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);_,_,rows,old,val,new,views,timings,states,roster,ds,ws,source=setup();prior=json.loads((ROOT/'training/reports/horn-expansion-v106-training.json').read_text());parents=[r for r in prior['results'] if r['variant']=='expanded'];train=old+new;assert set(train).isdisjoint(val);future=targets(rows,train);dv={v:i for i,v in enumerate(ds)};wv={v:i for i,v in enumerate(ws)};run=ROOT/'training/research-archives/future-attacks-v113';run.mkdir(exist_ok=False)
 raw=json.dumps(future,sort_keys=True,separators=(',',':')).encode();(run/'train-future-targets.json.gz').write_bytes(gzip.compress(raw,mtime=0));protocol=dict(experiment='Real-source TRAIN-only future pitch auxiliary at2,4,8attacks vs coefficient0control',horizons=list(HORIZONS),seeds=[17,29],variants=['control','future'],coefficient=.3,auxiliary_loss='Mean cross entropy of available labels across three horizons, relative to currently observed last attack; no fabricated labels or rhythm targets.',coverage={str(h):sum(v[k]!=-100 for v in future.values()) for k,h in enumerate(HORIZONS)},targets_sha256=sha(raw),train_rows=len(train),source_protocol=prior['protocol'],updates=512,checkpoints=[0,512],optimizer='Fresh AdamW lr.001 wd.01 clip1for both arms; identical full initialization, batches, fixed budget. Auxiliary gradients change shared GRU and total clipping in treatment.',schedule='Continue v106 source stream512..1024, same64old+64new. No reserved evaluation rows in training or label lookup.',inference='Export original29675parameter core only. Four original heads, raw argmax and physical MIDI mask unchanged. Auxiliary heads never used at inference.',limitations='Future notes are training targets only, never observed inputs. This is not phrase/harmony annotation or proof of musicality. Existing old/v112 sets are reused regression tests, not fresh validation.',warm_starts=[dict(seed=a['seed'],**{k:a['learning_curve'][-1][k] for k in ['weight_path','weight_sha256']}) for a in parents],installed=False)
 (ROOT/'training/reports/future-attacks-v113-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');results=[];started=time.time()
 for parent in parents:
  seed=parent['seed'];point=parent['learning_curve'][-1];assert sha((ROOT/point['weight_path']).read_bytes())==point['weight_sha256'];torch.manual_seed(seed+113000);initial=FutureAttackModel(len(ds),len(ws));missing=initial.load_state_dict(load_file(str(ROOT/point['weight_path'])),strict=False);assert set(missing.missing_keys)=={f'future.{k}.{part}' for k in range(3) for part in ['weight','bias']} and not missing.unexpected_keys;initial_state={k:v.clone() for k,v in initial.state_dict().items()};initial_hash=sha(save(initial_state));save_file(initial_state,str(run/f'initial-seed{seed}.safetensors'));initial_validation=evaluate(initial,rows,val,views,dv,wv);assert all(initial_validation[k]==point['validation'][k] for k in initial_validation if k!='sum_head_nll');assert abs(initial_validation['sum_head_nll']-point['validation']['sum_head_nll'])<1e-5;reference=RegisterWrittenModel(len(ds),len(ws));reference.load_state_dict(initial.inference_state());assert evaluate(reference,rows,val,views,dv,wv)==initial_validation;initial_cases=[dict(roster_index=k,**rollout(reference,rows[i],timings[i],states[i],ds,ws,True)) for k,i in enumerate(roster)];assert initial_cases==point['rollouts'];streams=list(zip(full_batches(old,seed,1024,64),full_batches(new,seed+100000,1024,64)))
  for variant in ['control','future']:
   m=FutureAttackModel(len(ds),len(ws));m.load_state_dict(initial_state);assert sha(save(m.state_dict()))==initial_hash;opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01);logs=[];md=hashlib.sha256();sd=hashlib.sha256();label_digest=hashlib.sha256()
   for stream_step,((_,a),(_,b)) in enumerate(streams,1):
    md.update(json.dumps(a,separators=(',',':')).encode()+b'\n');sd.update(json.dumps(b,separators=(',',':')).encode()+b'\n')
    if stream_step<=512:
     if stream_step==512:assert md.hexdigest()==point['main_schedule_sha256'] and sd.hexdigest()==point['supplement_schedule_sha256']
     continue
    step=stream_step-512;ids=a+b;m.train();x,n,y,anchors=batch(rows,ids,views,dv,wv);z=masked_heads(m,x,n,anchors,'relative');loss=sum((1 if k==0 else .3)*F.cross_entropy(v,y[:,k]) for k,v in enumerate(z));labels=torch.tensor([future[i] for i in ids]);label_digest.update(labels.numpy().tobytes());aux=[]
    for k,v in enumerate(m.future_logits(anchors)):
     valid=labels[:,k]!=-100
     if valid.any():aux.append(F.cross_entropy(v[valid],labels[valid,k]))
    extra=sum(aux)/len(aux);total=loss+(.3*extra if variant=='future' else 0);assert torch.isfinite(total);opt.zero_grad();total.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    if step%128==0:logs.append(dict(updates=step,main_loss=float(loss.detach()),auxiliary_loss=float(extra.detach())));print(seed,variant,logs[-1],flush=True)
   core=RegisterWrittenModel(len(ds),len(ws));core.load_state_dict(m.inference_state());va=evaluate(core,rows,val,views,dv,wv);assert va==evaluate(m,rows,val,views,dv,wv);cases=[dict(roster_index=k,**rollout(core,rows[i],timings[i],states[i],ds,ws,True)) for k,i in enumerate(roster)];path=ROOT/f'training/weights/research/future-attacks-v113-{variant}-seed{seed}-step512.safetensors';save_file(core.state_dict(),str(path));buf=io.BytesIO();torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),seed=seed,variant=variant,updates=512,protocol=protocol),buf);archive=run/f'{variant}-seed{seed}-step512-resume.pt.gz';archive.write_bytes(gzip.compress(buf.getvalue(),mtime=0));result=dict(seed=seed,variant=variant,initial_state_sha256=initial_hash,initial_current_core_validation_exact=True,initial_source_decisions_and_rollouts_exact=True,initial_archive_nll_delta=initial_validation['sum_head_nll']-point['validation']['sum_head_nll'],validation=va,rollouts=cases,summary=stats(cases),logs=logs,weight_path=str(path.relative_to(ROOT)),weight_sha256=sha(path.read_bytes()),resume_archive=str(archive.relative_to(ROOT)),resume_uncompressed_sha256=sha(buf.getvalue()),main_schedule_sha256=md.hexdigest(),supplement_schedule_sha256=sd.hexdigest(),label_schedule_sha256=label_digest.hexdigest());results.append(result);print('FINAL',seed,variant,va['pitch_accuracy'],result['summary'],flush=True)
   out=dict(protocol=protocol,results=results,complete=len(results)==4,new_optimizer_updates=512*len(results),seconds=time.time()-started,music_quality_verified=False,installed=False,decision='RESEARCH_ONLY_NO_PROMOTION');(ROOT/'training/reports/future-attacks-v113-training.json').write_text(json.dumps(out,indent=2)+'\n')
 print('COMPLETE',flush=True)
if __name__=='__main__':main()
