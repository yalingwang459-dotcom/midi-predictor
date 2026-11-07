#!/usr/bin/env python3
"""Verify frozen splits, common capacity/vocabulary, equal updates and exact replays."""
import gzip,hashlib,importlib.util,json,sys
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from safetensors.torch import load_file
from training.fixed_update_batches import fixed_batches
from training.meter_written_attack import MeterWrittenModel
from training.relative_written_attack import masked_heads
ROOT=Path(__file__).resolve().parents[1]
def main():
 torch.set_num_threads(1);spec=importlib.util.spec_from_file_location('v97',ROOT/'scripts/train-expanded-corpus-v97.py');pilot=importlib.util.module_from_spec(spec);spec.loader.exec_module(pilot);base=pilot.load_base();path=ROOT/'training/reports/expanded-corpus-v97-training.json';r=json.loads(path.read_text());p=r['protocol'];raw=gzip.decompress((ROOT/'training/research-archives/spacing-events-v90/review-records.jsonl.gz').read_bytes());newraw=gzip.decompress((ROOT/'training/research-archives/division-sources-v96/review-records.jsonl.gz').read_bytes());assert hashlib.sha256(raw).hexdigest()==p['data_sha256'] and hashlib.sha256(newraw).hexdigest()==p['new_record_sha256'];old=[json.loads(s) for s in raw.splitlines()];new=[json.loads(s) for s in newraw.splitlines()];rows=old+new;views,timings,states,hashes=pilot.prepare(rows,base);assert hashes==p['source_hashes'];original=json.loads((ROOT/'training/reports/work-balanced-v96-protocol.json').read_text());assert p['roster']==original['roster'] and p['validation_work_groups']==original['validation_work_groups'];fixed=[i for i,x in enumerate(old) if x['canonical_work'] in p['train_work_groups']];val=[i for i,x in enumerate(old) if x['canonical_work'] in p['validation_work_groups']];expanded=fixed+list(range(len(old),len(rows)));assert {rows[i]['split_group'] for i in expanded}.isdisjoint({rows[i]['split_group'] for i in val})
 assert p['durations']==['UNKNOWN']+sorted({rows[i]['target']['written_duration_quarters'] for i in expanded},key=Fraction);assert p['waits']==['UNKNOWN']+sorted({base.wait(rows[i]) for i in expanded},key=Fraction);dv={x:i for i,x in enumerate(p['durations'])};wv={x:i for i,x in enumerate(p['waits'])};assert len({m['parameters'] for m in r['results']})==1;digests={}
 for model in r['results']:
  pool=expanded if model['variant'].startswith('expanded') else fixed;counts=Counter();coverage=defaultdict(set);digest=hashlib.sha256()
  schedule=list(fixed_batches(pool,model['seed'],p['fixed_updates'],p['batch']));assert len(schedule)==model['updates']==204
  for epoch,ids in schedule:
   assert not coverage[epoch].intersection(ids);coverage[epoch].update(ids);counts.update(rows[i]['canonical_work'] for i in ids);digest.update(json.dumps(ids,separators=(',',':')).encode()+b'\n')
  assert dict(counts)==model['actual_record_exposures'];assert [dict(pass_index=k,unique_source_records=len(v),complete=len(v)==len(pool)) for k,v in coverage.items()]==model['pass_coverage'];model['training_batch_schedule_sha256']=digest.hexdigest();digests[model['seed'],model['variant']]=digest.hexdigest()
  file=ROOT/model['weight_path'];assert hashlib.sha256(file.read_bytes()).hexdigest()==model['weight_sha256'];assert hashlib.sha256(gzip.decompress((ROOT/model['resume_archive']).read_bytes())).hexdigest()==model['resume_uncompressed_sha256'];m=MeterWrittenModel(len(p['durations']),len(p['waits']));m.load_state_dict(load_file(str(file)));m.eval()
  for k in [0,10,20]:
   item=p['roster'][k];i=next(i for i,x in enumerate(rows) if all(x[key]==value for key,value in item.items()));assert base.rollout(m,rows[i],timings[i],states[i],p['durations'],p['waits'],True)['events']==model['rollouts'][k]['events']
  directions=[]
  with torch.no_grad():
   for at in range(0,len(val),128):
    ids=val[at:at+128];x,n,y,a=base.batch(rows,ids,views,dv,wv);directions.extend((masked_heads(m,x,n,a,'relative')[0].argmax(-1)-127).tolist())
  model['source_prefix_top1_direction_fractions']=dict(down=sum(v<0 for v in directions)/len(directions),same=sum(v==0 for v in directions)/len(directions),up=sum(v>0 for v in directions)/len(directions));metrics=model['validation']['per_work'];model['validation_macro_work_pitch_accuracy']=sum(x['pitch_correct']/x['n'] for x in metrics.values())/len(metrics)
 for seed in p['seeds']:
  for corpus in ['fixed','expanded']:assert digests[seed,corpus+'_target']==digests[seed,corpus+'_work']
 r['verification']=dict(data_and_source_hashes_verified=True,shared_training_only_vocabulary=True,unchanged_validation_and_roster=True,collection_group_train_only=True,all_models_equal_capacity=True,all_models_204_updates=True,within_corpus_schedules_identical_across_weighting=True,all_exposures_and_pass_coverage_reconstructed=True,frozen_case_replays=24,weight_and_resume_hashes_verified=True);path.write_text(json.dumps(r,indent=2)+'\n');print(r['verification'])
if __name__=='__main__':main()
