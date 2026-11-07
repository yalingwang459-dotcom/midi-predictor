#!/usr/bin/env python3
import gzip,hashlib,importlib.util,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from safetensors.torch import load_file
from training.meter_written_attack import MeterWrittenModel
from training.relative_written_attack import masked_heads
from training.work_balanced_objective import work_weights
ROOT=Path(__file__).resolve().parents[1]
def main():
 torch.set_num_threads(1);spec=importlib.util.spec_from_file_location('v96',ROOT/'scripts/train-work-balanced-v96.py');pilot=importlib.util.module_from_spec(spec);spec.loader.exec_module(pilot);path=ROOT/'training/reports/work-balanced-v96-training.json';r=json.loads(path.read_text());p=r['protocol'];old=json.loads((ROOT/'training/reports/meter-attacks-v94-training.json').read_text());raw=gzip.decompress((ROOT/'training/research-archives/spacing-events-v90/review-records.jsonl.gz').read_bytes());assert hashlib.sha256(raw).hexdigest()==p['data_sha256'];rows=[json.loads(s) for s in raw.splitlines()];views,timings,states,audit,hashes=pilot.prepare(rows);assert hashes==p['source_hashes'];train=[x for x in rows if x['canonical_work'] in p['train_work_groups']];assert work_weights([x['canonical_work'] for x in train])==p['training_work_weights']
 for work,count in p['training_work_counts'].items():assert abs(count*p['training_work_weights'][work]-len(train)/4)<1e-10
 for model in r['results']:
  file=ROOT/model['weight_path'];assert hashlib.sha256(file.read_bytes()).hexdigest()==model['weight_sha256'];assert hashlib.sha256(gzip.decompress((ROOT/model['resume_archive']).read_bytes())).hexdigest()==model['resume_uncompressed_sha256'];state=load_file(str(file));net=MeterWrittenModel(len(p['durations']),len(p['waits']));net.load_state_dict(state);net.eval()
  if model['variant']=='per_target':
   control=next(x for x in old['results'] if x['seed']==model['seed'] and x['variant']=='meter_on');original=load_file(str(ROOT/control['weight_path']));assert all(torch.equal(state[k],v) for k,v in original.items());assert model['validation']==control['validation'];assert [c['events'] for c in model['rollouts']]==[c['events'] for c in control['rollouts']];model['control_bitwise_equal_to_v94']=True
  for k in [0,10,20]:
   item=p['roster'][k];i=next(i for i,row in enumerate(rows) if all(row[key]==value for key,value in item.items()));assert pilot.rollout(net,rows[i],timings[i],states[i],p['durations'],p['waits'],True)['events']==model['rollouts'][k]['events']
  validation_ids=[i for i,row in enumerate(rows) if row['canonical_work'] in p['validation_work_groups']];directions=[]
  with torch.no_grad():
   for at in range(0,len(validation_ids),128):
    ids=validation_ids[at:at+128];x,n,y,a=pilot.batch(rows,ids,views,{v:i for i,v in enumerate(p['durations'])},{v:i for i,v in enumerate(p['waits'])});directions.extend((masked_heads(net,x,n,a,'relative')[0].argmax(-1)-127).tolist())
  model['source_prefix_top1_direction_fractions']=dict(down=sum(v<0 for v in directions)/len(directions),same=sum(v==0 for v in directions)/len(directions),up=sum(v>0 for v in directions)/len(directions))
  metrics=model['validation']['per_work'];model['validation_macro_work_pitch_accuracy']=sum(x['pitch_correct']/x['n'] for x in metrics.values())/len(metrics)
 r['verification']=dict(control_bitwise_equal_to_v94=True,weight_and_resume_hashes_verified=True,frozen_case_replays=12,equal_total_loss_mass_per_training_work=True,expanded_sources_not_used=True);path.write_text(json.dumps(r,indent=2)+'\n')
 source=json.loads((ROOT/'training/reports/division-sources-v96-audit.json').read_text());file=ROOT/'training/research-archives/division-sources-v96/review-records.jsonl.gz';content=gzip.decompress(file.read_bytes());assert hashlib.sha256(content).hexdigest()==source['uncompressed_sha256'];new=[json.loads(s) for s in content.splitlines()];assert len(new)==1710;assert len(set(x['canonical_work'] for x in new))==3;assert set(x['split_group'] for x in new)=={'Playford:DivisionViolin:1685'};assert all(x['source_line'].endswith(':violin') and not x['training_admitted'] for x in new)
 for work in source['sources']:
  original=ROOT/'training/source-candidates'/('division-violin-'+work['canonical_work'].rsplit(':',1)[-1])/Path(work['source_path']).name;assert hashlib.sha256(original.read_bytes()).hexdigest()==work['source_sha256']
 print('Both controls bitwise match v94; twelve replays, equal work mass, four resume hashes, and1710new lead-only review records verified.')
if __name__=='__main__':main()
