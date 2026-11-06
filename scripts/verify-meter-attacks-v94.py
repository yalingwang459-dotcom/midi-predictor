#!/usr/bin/env python3
"""Verify data/source identity, frozen replays and no future-target use in rollout."""
import copy,gzip,hashlib,importlib.util,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from safetensors.torch import load_file
from training.meter_written_attack import MeterWrittenModel
ROOT=Path(__file__).resolve().parents[1]
def main():
 spec=importlib.util.spec_from_file_location('meter_pilot',ROOT/'scripts/train-meter-attacks-v94.py');pilot=importlib.util.module_from_spec(spec);spec.loader.exec_module(pilot);torch.set_num_threads(1);path=ROOT/'training/reports/meter-attacks-v94-training.json';r=json.loads(path.read_text());p=r['protocol'];raw=gzip.decompress((ROOT/'training/research-archives/spacing-events-v90/review-records.jsonl.gz').read_bytes());assert hashlib.sha256(raw).hexdigest()==p['data_sha256'];rows=[json.loads(s) for s in raw.splitlines()];views,timings,states,audit,hashes=pilot.prepare(rows);assert hashes==p['source_hashes'] and audit==p['source_phase_audit'];old=json.loads((ROOT/'training/reports/relative-attacks-v92-protocol.json').read_text())
 for key in ['data_sha256','train_work_groups','validation_work_groups','train_records','validation_records','roster','durations','waits','epochs','batch','seeds','learning_rate']:assert p[key]==old[key]
 assert len({m['parameters'] for m in r['results']})==1
 for m in r['results']:
  file=ROOT/m['weight_path'];assert hashlib.sha256(file.read_bytes()).hexdigest()==m['weight_sha256'];assert hashlib.sha256(gzip.decompress((ROOT/m['resume_archive']).read_bytes())).hexdigest()==m['resume_uncompressed_sha256'];net=MeterWrittenModel(len(p['durations']),len(p['waits']));net.load_state_dict(load_file(str(file)))
  for k in [0,10,20]:
   item=p['roster'][k];i=next(i for i,row in enumerate(rows) if all(row[key]==value for key,value in item.items()));case=pilot.rollout(net,rows[i],timings[i],states[i],p['durations'],p['waits'],m['variant']=='meter_on');assert case['events']==m['rollouts'][k]['events']
   if k==10:
    changed=copy.deepcopy(rows[i]);changed['target']['pitch']=0;changed['target']['written_duration_quarters']='999';changed['target_intervening_timing']=[dict(role='rest',pitch=None,written_duration_quarters='999')];assert pilot.rollout(net,changed,timings[i],states[i],p['durations'],p['waits'],m['variant']=='meter_on')['events']==case['events']
 r['verification']=dict(source_and_data_hashes_verified=True,equal_capacity=True,frozen_case_replays=12,future_target_mutation_invariance_cases=4,protocol_groups_and_roster_match_v92=True);path.write_text(json.dumps(r,indent=2)+'\n');print(r['verification'])
if __name__=='__main__':main()
