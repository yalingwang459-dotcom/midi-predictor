#!/usr/bin/env python3
"""Verify near-equal capacity, shared initialization, fixed schedule and replay."""
import gzip,hashlib,importlib.util,io,json,sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from safetensors.torch import load_file
from training.attention_written_attack import AttentionWrittenModel
from training.meter_written_attack import MeterWrittenModel
from training.fixed_update_batches import fixed_batches
ROOT=Path(__file__).resolve().parents[1]
def main():
 torch.set_num_threads(1);spec=importlib.util.spec_from_file_location('v101',ROOT/'scripts/train-attention-context-v101.py');pilot=importlib.util.module_from_spec(spec);spec.loader.exec_module(pilot);expanded=pilot.load_pilot();base=expanded.load_base();path=ROOT/'training/reports/attention-context-v101-training.json';r=json.loads(path.read_text());p=r['protocol'];prior_path=ROOT/'training/reports/continued-learning-v99-training.json';assert hashlib.sha256(prior_path.read_bytes()).hexdigest()==p['gru_comparator_report_sha256'];prior=json.loads(prior_path.read_text());old=[json.loads(s) for s in gzip.decompress((ROOT/'training/research-archives/spacing-events-v90/review-records.jsonl.gz').read_bytes()).splitlines()];new=[json.loads(s) for s in gzip.decompress((ROOT/'training/research-archives/division-sources-v96/review-records.jsonl.gz').read_bytes()).splitlines()];rows=old+new;train=[i for i,x in enumerate(old) if x['canonical_work'] in p['train_work_groups']]+list(range(len(old),len(rows)));val=[i for i,x in enumerate(old) if x['canonical_work'] in p['validation_work_groups']];views,timings,states,hashes=expanded.prepare(rows,base);assert hashes==p['source_hashes'];assert p['roster']==prior['protocol']['roster'];dv={v:i for i,v in enumerate(p['durations'])};wv={v:i for i,v in enumerate(p['waits'])}
 for control in r['frozen_gru_controls']:
  source=next(m for m in prior['results'] if m['seed']==control['seed']);assert control['learning_curve']==source['learning_curve']
 for model in r['results']:
  seed=model['seed'];torch.manual_seed(seed);gru=MeterWrittenModel(len(p['durations']),len(p['waits']));torch.manual_seed(seed);initial=AttentionWrittenModel(len(p['durations']),len(p['waits']));shared=hashlib.sha256()
  for k,v in gru.state_dict().items():
   if k.startswith(('pitch.','role.','heads.')):assert torch.equal(v,initial.state_dict()[k]);shared.update(k.encode()+v.numpy().tobytes())
  assert shared.hexdigest()==model['shared_initialization_sha256'];assert sum(x.numel() for x in initial.parameters())==model['parameters']==29079;assert sum(x.numel() for x in gru.parameters())==29090
  digest=hashlib.sha256();counts=Counter()
  for _,ids in fixed_batches(train,seed,1024,p['batch']):digest.update(json.dumps(ids,separators=(',',':')).encode()+b'\n');counts.update(rows[i]['canonical_work'] for i in ids)
  assert digest.hexdigest()==model['full_batch_schedule_sha256'] and dict(counts)==model['record_exposures']
  for point in model['learning_curve']:
   file=ROOT/point['weight_path'];assert hashlib.sha256(file.read_bytes()).hexdigest()==point['weight_sha256'];state=load_file(str(file));net=AttentionWrittenModel(len(p['durations']),len(p['waits']));net.load_state_dict(state);assert state['encoder.layers.0.linear1.weight'].shape==torch.Size([69,32]);assert base.evaluate(net,rows,train,views,dv,wv)==point['train'] and base.evaluate(net,rows,val,views,dv,wv)==point['validation']
   for k in [0,10,20]:
    item=p['roster'][k];i=next(i for i,x in enumerate(rows) if all(x[key]==value for key,value in item.items()));assert base.rollout(net,rows[i],timings[i],states[i],p['durations'],p['waits'],True)['events']==point['rollouts'][k]['events']
   content=gzip.decompress((ROOT/point['resume_archive']).read_bytes());assert hashlib.sha256(content).hexdigest()==point['resume_uncompressed_sha256'];cp=torch.load(io.BytesIO(content),map_location='cpu',weights_only=False);assert {float(s['step']) for s in cp['optimizer']['state'].values()}=={float(point['updates'])};assert all(torch.equal(v,cp['model'][k]) for k,v in state.items())
 r['verification']=dict(source_hashes_and_roster_unchanged=True,frozen_gru_controls_unchanged=True,attention_parameters=29079,gru_parameters=29090,shared_initialization_verified=True,all1024batches_and_exposures_verified=True,all_milestone_metrics_reproduced=True,frozen_case_replays=18,all_weight_optimizer_counter_and_resume_hashes_verified=True);path.write_text(json.dumps(r,indent=2)+'\n');print(r['verification'])
if __name__=='__main__':main()
