#!/usr/bin/env python3
"""Verify optimizer/sampler continuity and all fixed milestone artifacts."""
import gzip,hashlib,importlib.util,io,json,sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from safetensors.torch import load_file
from training.meter_written_attack import MeterWrittenModel
from training.fixed_update_batches import fixed_batches
ROOT=Path(__file__).resolve().parents[1]
def main():
 torch.set_num_threads(1);spec=importlib.util.spec_from_file_location('resume_pilot',ROOT/'scripts/continue-source-learning-v99.py');pilot=importlib.util.module_from_spec(spec);spec.loader.exec_module(pilot);expanded=pilot.load_pilot();base=expanded.load_base();path=ROOT/'training/reports/continued-learning-v99-training.json';r=json.loads(path.read_text());p=r['protocol'];old=[json.loads(s) for s in gzip.decompress((ROOT/'training/research-archives/spacing-events-v90/review-records.jsonl.gz').read_bytes()).splitlines()];new=[json.loads(s) for s in gzip.decompress((ROOT/'training/research-archives/division-sources-v96/review-records.jsonl.gz').read_bytes()).splitlines()];rows=old+new;train=[i for i,x in enumerate(old) if x['canonical_work'] in p['train_work_groups']]+list(range(len(old),len(rows)));val=[i for i,x in enumerate(old) if x['canonical_work'] in p['validation_work_groups']];views,timings,states,hashes=expanded.prepare(rows,base);assert hashes==p['source_hashes'];dv={v:i for i,v in enumerate(p['durations'])};wv={v:i for i,v in enumerate(p['waits'])};prior=json.load((ROOT/'training/reports/expanded-corpus-v97-training.json').open());assert p['roster']==prior['protocol']['roster'];assert {rows[i]['split_group'] for i in train}.isdisjoint({rows[i]['split_group'] for i in val})
 for model in r['results']:
  seed=model['seed'];original=next(x for x in prior['results'] if x['seed']==seed and x['variant']=='expanded_target');schedule=list(fixed_batches(train,seed,1024,p['batch']));digest=hashlib.sha256()
  for _,ids in schedule[:204]:digest.update(json.dumps(ids,separators=(',',':')).encode()+b'\n')
  assert digest.hexdigest()==original['training_batch_schedule_sha256'];counts=Counter(rows[i]['canonical_work'] for _,ids in schedule[204:] for i in ids);assert dict(counts)==model['new_record_exposures'];checkpoint_raw=gzip.decompress((ROOT/original['resume_archive']).read_bytes());assert hashlib.sha256(checkpoint_raw).hexdigest()==original['resume_uncompressed_sha256'];initial=torch.load(io.BytesIO(checkpoint_raw),map_location='cpu',weights_only=False);assert {float(s['step']) for s in initial['optimizer']['state'].values()}=={204.}
  for point in model['learning_curve']:
   assert hashlib.sha256((ROOT/point['weight_path']).read_bytes()).hexdigest()==point['weight_sha256'];state=load_file(str(ROOT/point['weight_path']));net=MeterWrittenModel(len(p['durations']),len(p['waits']));net.load_state_dict(state)
   assert base.evaluate(net,rows,train,views,dv,wv)==point['train'] and base.evaluate(net,rows,val,views,dv,wv)==point['validation']
   for k in [0,10,20]:
    item=p['roster'][k];i=next(i for i,x in enumerate(rows) if all(x[key]==value for key,value in item.items()));assert base.rollout(net,rows[i],timings[i],states[i],p['durations'],p['waits'],True)['events']==point['rollouts'][k]['events']
   if not point['baseline']:
    content=gzip.decompress((ROOT/point['resume_archive']).read_bytes());assert hashlib.sha256(content).hexdigest()==point['resume_uncompressed_sha256'];cp=torch.load(io.BytesIO(content),map_location='cpu',weights_only=False);assert cp['updates']==point['updates'];assert {float(s['step']) for s in cp['optimizer']['state'].values()}=={float(point['updates'])};assert all(torch.equal(v,cp['model'][k]) for k,v in state.items())
 r['verification']=dict(source_hashes_and_splits_unchanged=True,first204batch_hashes_match_v97=True,all820added_update_exposures_reconstructed=True,optimizer_counters_204_512_1024_verified=True,all_milestone_metrics_reproduced=True,frozen_case_replays=18,all_weight_and_resume_hashes_verified=True);path.write_text(json.dumps(r,indent=2)+'\n');print(r['verification'])
if __name__=='__main__':main()
