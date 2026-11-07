#!/usr/bin/env python3
"""Matched continuation association vs next-only, from both frozen v99 cores."""
import gzip,hashlib,importlib.util,io,json,sys,time
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.contrastive_written_attack import ContrastiveWrittenModel,association_loss
from training.continuation_pairs import continuation_pairs
from training.fixed_update_batches import fixed_batches
from training.relative_written_attack import masked_heads
from training.attack_rollout_diagnostics import diagnose
ROOT=Path(__file__).resolve().parents[1]
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 spec=importlib.util.spec_from_file_location('v99',ROOT/'scripts/continue-source-learning-v99.py');v99=importlib.util.module_from_spec(spec);spec.loader.exec_module(v99);pilot=v99.load_pilot();base=pilot.load_base();old=json.loads((ROOT/'training/reports/continued-learning-v99-training.json').read_text());p=old['protocol'];rows=[]
 for path,key in [('spacing-events-v90','data_sha256'),('division-sources-v96','new_record_sha256')]:
  raw=gzip.decompress((ROOT/f'training/research-archives/{path}/review-records.jsonl.gz').read_bytes());assert sha(raw)==p[key];rows.extend(json.loads(s) for s in raw.splitlines())
 train=[i for i,r in enumerate(rows) if r['canonical_work'] in p['train_work_groups'] or r['canonical_work'].startswith('Anonymous:Playford1685:DivisionViolin:')];val=[i for i,r in enumerate(rows) if r['canonical_work'] in p['validation_work_groups']];assert(len(train),len(val))==(5984,1673)
 views,timings,states,hashes=pilot.prepare(rows,base);assert hashes==p['source_hashes'];durations,waits=p['durations'],p['waits'];dv={v:i for i,v in enumerate(durations)};wv={v:i for i,v in enumerate(waits)};lookup={(r['canonical_work'],r['source_line'],r['source_target_event_index']):i for i,r in enumerate(rows)};roster=[lookup[r['canonical_work'],r['source_line'],r['source_target_event_index']] for r in p['roster']]
 pairs=continuation_pairs(rows);valid=[i for i in train if pairs[i]['valid']];desc=torch.tensor([pairs[i]['descriptor'] for i in valid]);mean=desc.mean(0);std=desc.std(0).clamp_min(1e-6);normalized={i:(torch.tensor(pairs[i]['descriptor'])-mean)/std for i in valid}
 run=ROOT/'training/research-archives/continuation-association-v102';run.mkdir(exist_ok=False)
 protocol=dict(p,experiment='v102 matched source-future association; no future input at inference',resume_from_updates=1024,checkpoints=[1024,1280,1536],maximum_updates=1536,added_updates_per_model=512,variants=['next_only','association'],association_weight=.1,temperature=.1,horizon=8,descriptor_mean=mean.tolist(),descriptor_std=std.tolist(),valid_training_pairs=len(valid),pairs_sha256=sha(json.dumps(pairs,sort_keys=True).encode()),selection='All two seeds and all predetermined milestones; no best checkpoint selection',limitations='Nonmatching source futures are association negatives, not universally bad music. Source association does not certify musicality. Same original raw greedy decoder and physical MIDI bounds only.',inference='Original 29090 parameter core, one next attack only. No future descriptor, projection, source bank, correction or reranking.',resumed_models=[dict(seed=r['seed'],checkpoint=r['learning_curve'][-1]['resume_archive'],sha256=r['learning_curve'][-1]['resume_uncompressed_sha256']) for r in old['results']])
 (ROOT/'training/reports/continuation-association-v102-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');results=[];started=time.time()
 for prior in old['results']:
  seed=prior['seed'];baseline=prior['learning_curve'][-1];raw=gzip.decompress((ROOT/baseline['resume_archive']).read_bytes());assert sha(raw)==baseline['resume_uncompressed_sha256'];ck=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False)
  for variant in protocol['variants']:
   ck=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False);assert all(int(v['step'])==1024 for v in ck['optimizer']['state'].values())
   torch.manual_seed(seed);m=ContrastiveWrittenModel(len(durations),len(waits));missing=m.load_state_dict(ck['model'],strict=False);assert set(missing.missing_keys)=={'context_projection.weight','context_projection.bias'} and not missing.unexpected_keys;core=[v for k,v in m.named_parameters() if not k.startswith('context_projection.')];opt=torch.optim.AdamW(core,lr=p['learning_rate']);opt.load_state_dict(ck['optimizer']);opt.add_param_group({'params':m.context_projection.parameters()});torch.set_rng_state(ck['torch_rng']);assert base.evaluate(m,rows,train,views,dv,wv)==baseline['train'];assert base.evaluate(m,rows,val,views,dv,wv)==baseline['validation'];curve=[dict(baseline,baseline=True)];logs=[];schedule=hashlib.sha256()
   for step,(_,ids) in enumerate(fixed_batches(train,seed,1536,p['batch']),1):
    schedule.update(json.dumps(ids,separators=(',',':')).encode()+b'\n')
    if step<=1024:continue
    m.train();x,n,y,a=base.batch(rows,ids,views,dv,wv);z=masked_heads(m,x,n,a,'relative');nextloss=sum((1 if j==0 else .3)*F.cross_entropy(head,y[:,j]) for j,head in enumerate(z));aux=nextloss*0
    if variant=='association':
     pos=[j for j,i in enumerate(ids) if i in normalized];_,context=m.forward_with_context(x,n);aux=association_loss(context[pos],torch.stack([normalized[ids[j]] for j in pos]),[pairs[ids[j]]['key'] for j in pos])
    loss=nextloss+.1*aux;assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    if step%128==0:logs.append(dict(updates=step,next_loss=float(nextloss.detach()),association_loss=float(aux.detach())));print(seed,variant,logs[-1],flush=True)
    if step in [1280,1536]:
     tr=base.evaluate(m,rows,train,views,dv,wv);va=base.evaluate(m,rows,val,views,dv,wv);cases=[dict(roster_index=k,**base.rollout(m,rows[i],timings[i],states[i],durations,waits,True)) for k,i in enumerate(roster)];file=ROOT/f'training/weights/research/continuation-association-v102-{variant}-seed{seed}-step{step}.safetensors';save_file(m.state_dict(),str(file));buf=io.BytesIO();torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),seed=seed,updates=step,variant=variant,protocol=protocol),buf);checkpoint=run/f'{variant}-seed{seed}-step{step}-resume.pt.gz';checkpoint.write_bytes(gzip.compress(buf.getvalue(),mtime=0));curve.append(dict(updates=step,train=tr,validation=va,rollouts=cases,weight_path=str(file.relative_to(ROOT)),weight_sha256=sha(file.read_bytes()),resume_archive=str(checkpoint.relative_to(ROOT)),resume_uncompressed_sha256=sha(buf.getvalue()),schedule_sha256=schedule.hexdigest(),baseline=False));print('MILESTONE',seed,variant,step,'validation',va['pitch_accuracy'],'same24',sum(c['same24'] for c in cases),flush=True)
   results.append(dict(seed=seed,variant=variant,parameters=sum(v.numel() for v in m.parameters()),loss_log=logs,learning_curve=curve,schedule_sha256=schedule.hexdigest(),baseline_metrics_exact=True))
   report=dict(protocol=protocol,results=results,seconds=time.time()-started,new_optimizer_updates=512*len(results),complete=len(results)==4,music_quality_verified=False,installed=False);(ROOT/'training/reports/continuation-association-v102-training.json').write_text(json.dumps(report,indent=2)+'\n')
 print('COMPLETE',flush=True)
if __name__=='__main__':main()
