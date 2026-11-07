#!/usr/bin/env python3
"""Fresh compact attention vs frozen1024-update GRU controls, no output correction."""
import gzip,hashlib,importlib.util,json,sys,time
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from training.attention_written_attack import AttentionWrittenModel
from training.meter_written_attack import MeterWrittenModel
from training.relative_written_attack import masked_heads
from training.fixed_update_batches import fixed_batches
ROOT=Path(__file__).resolve().parents[1]
def load_pilot():
 spec=importlib.util.spec_from_file_location('expanded',ROOT/'scripts/train-expanded-corpus-v97.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);pilot=load_pilot();base=pilot.load_base();prior_path=ROOT/'training/reports/continued-learning-v99-training.json';prior=json.loads(prior_path.read_text());p=prior['protocol'];raw=gzip.decompress((ROOT/'training/research-archives/spacing-events-v90/review-records.jsonl.gz').read_bytes());newraw=gzip.decompress((ROOT/'training/research-archives/division-sources-v96/review-records.jsonl.gz').read_bytes());assert hashlib.sha256(raw).hexdigest()==p['data_sha256'] and hashlib.sha256(newraw).hexdigest()==p['new_record_sha256'];old=[json.loads(s) for s in raw.splitlines()];rows=old+[json.loads(s) for s in newraw.splitlines()];train=[i for i,x in enumerate(old) if x['canonical_work'] in p['train_work_groups']]+list(range(len(old),len(rows)));val=[i for i,x in enumerate(old) if x['canonical_work'] in p['validation_work_groups']];views,timings,states,hashes=pilot.prepare(rows,base);assert hashes==p['source_hashes'];durations,waits=p['durations'],p['waits'];dv={v:i for i,v in enumerate(durations)};wv={v:i for i,v in enumerate(waits)};lookup={(x['canonical_work'],x['source_line'],x['source_target_event_index']):i for i,x in enumerate(rows)};roster=[lookup[x['canonical_work'],x['source_line'],x['source_target_event_index']] for x in p['roster']];run=ROOT/'training/runs/attention-context-v101-verified';run.mkdir(exist_ok=False)
 protocol=dict(p);protocol.update(experiment='Encoder architecture comparison: compact single-layer causal attention vs existing adequately trained GRU.',initialization='Fresh attention per seed; shared pitch/role/output initialization matches reconstructed GRU seed. Encoder weights inherently differ.',optimizer_restored=False,resume_from_updates=0,added_updates_per_model=1024,sampler_restored='Not resumed: same deterministic fixed_batches schedule from first update.',gru_comparator_report_sha256=hashlib.sha256(prior_path.read_bytes()).hexdigest(),attention_architecture='input30->32, 1causal layer, 4heads, FFN69 GELU, dropout0, sinusoidal positions, norm32, project48, same next-attack heads',checkpoint_selection='All fixed204/512/1024milestones and both seeds reported; final1024endpoint, no seed selection.',parameter_scope='Attention29079vsGRU29090; difference11(.038%). Shared modules match initialization, not entire encoder state.',decision_scope='No automatic promotion or installer; same raw rollout checks and no decoder changes.')
 protocol.pop('resumed_models',None);(ROOT/'training/reports/attention-context-v101-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');results=[];start=time.time()
 for seed in [17,29]:
  torch.manual_seed(seed);gru=MeterWrittenModel(len(durations),len(waits));torch.manual_seed(seed);m=AttentionWrittenModel(len(durations),len(waits));shared=hashlib.sha256()
  for k,v in gru.state_dict().items():
   if k.startswith(('pitch.','role.','heads.')):assert torch.equal(v,m.state_dict()[k]);shared.update(k.encode()+v.numpy().tobytes())
  opt=torch.optim.AdamW(m.parameters(),lr=p['learning_rate']);exposures=Counter();digest=hashlib.sha256();curve=[];losses=[]
  for step,(_,ids) in enumerate(fixed_batches(train,seed,1024,p['batch']),1):
   digest.update(json.dumps(ids,separators=(',',':')).encode()+b'\n');exposures.update(rows[i]['canonical_work'] for i in ids);m.train();x,n,y,a=base.batch(rows,ids,views,dv,wv);z=masked_heads(m,x,n,a,'relative');loss=sum((1 if j==0 else .3)*F.cross_entropy(head,y[:,j]) for j,head in enumerate(z));assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
   if step%100==0:losses.append(dict(updates=step,loss=float(loss.detach())));print(seed,step,float(loss.detach()),flush=True)
   if step in [204,512,1024]:
    training=base.evaluate(m,rows,train,views,dv,wv);validation=base.evaluate(m,rows,val,views,dv,wv);cases=[dict(roster_index=k,**base.rollout(m,rows[i],timings[i],states[i],durations,waits,True)) for k,i in enumerate(roster)];file=ROOT/f'training/weights/research/attention-context-v101-seed{seed}-step{step}.safetensors';save_file(m.state_dict(),str(file));torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),seed=seed,updates=step,protocol=protocol,sampler_scope='Reconstruct deterministic fixed_batches and skip completed updates.'),run/f'seed{seed}-step{step}-resume.pt');curve.append(dict(updates=step,train=training,validation=validation,weight_path=str(file.relative_to(ROOT)),weight_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),rollouts=cases));print('MILESTONE',seed,step,'train',training['pitch_accuracy'],'validation',validation['pitch_accuracy'],flush=True)
  results.append(dict(seed=seed,architecture='attention',parameters=sum(p.numel() for p in m.parameters()),updates=1024,shared_initialization_sha256=shared.hexdigest(),full_batch_schedule_sha256=digest.hexdigest(),record_exposures=dict(exposures),loss_log=losses,learning_curve=curve))
 controls=[dict(seed=m['seed'],architecture='gru',parameters=m['parameters'],new_updates=0,learning_curve=m['learning_curve']) for m in prior['results']];report=dict(status='COMPACT_CAUSAL_ATTENTION_ARCHITECTURE_TEST_NOT_MUSIC_APPROVAL',protocol=protocol,results=results,frozen_gru_controls=controls,seconds=time.time()-start,new_optimizer_updates=2048,research_training_performed=True,production_corpus_admitted=False,music_quality_verified=False,installed=False);(ROOT/'training/reports/attention-context-v101-training.json').write_text(json.dumps(report,indent=2)+'\n');print('COMPLETE',flush=True)
if __name__=='__main__':main()
