#!/usr/bin/env python3
"""Reload count artifact and frozen neural weights; no parameter fitting here."""
import hashlib,importlib.util,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.interval_count_baseline import IntervalCounts
from training.register_written_attack import RegisterWrittenModel,rollout

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);spec=importlib.util.spec_from_file_location('v110',ROOT/'scripts/audit-interval-baselines-v110.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);_,_,rows,old,val,new,views,timings,states,roster,durations,waits,source=module.setup();r=json.loads((ROOT/'training/reports/interval-baselines-v110-audit.json').read_text());path=ROOT/'training/research-archives/interval-baselines-v110/count-model.json';assert hashlib.sha256(path.read_bytes()).hexdigest()==r['count_model_sha256'];counts=IntervalCounts.from_payload(json.loads(path.read_text()))
 for result in r['count_models']:
  actual=module.count_metrics(counts,result['order'],rows,val);assert actual['pitch_accuracy']==result['validation']['pitch_accuracy'];assert abs(actual['pitch_nll']-result['validation']['pitch_nll'])<1e-10
 checks=[]
 for parent in r['protocol']['neural_parents']:
  file=ROOT/parent['weight_path'];assert hashlib.sha256(file.read_bytes()).hexdigest()==parent['weight_sha256'];model=RegisterWrittenModel(len(durations),len(waits));model.load_state_dict(load_file(str(file)))
  for kind in ['neural',0,1,2,4]:
   expected=next(x for x in r['rollouts'] if x['seed']==parent['seed'] and x['pitch_model']==kind)
   for k in [0,10,20]:
    i=roster[k];policy=None if kind=='neural' else lambda context,order=kind:int(counts.probabilities(context,order).argmax());actual=rollout(model,rows[i],timings[i],states[i],durations,waits,True,pitch_policy=policy);assert all(actual[key]==expected['cases'][k][key] for key in actual);checks.append(dict(seed=parent['seed'],pitch_model=kind,roster_index=k,exact=True))
 out=dict(all_checks_passed=True,reloaded_count_validation_metrics_match=True,saved_model_raw_replays=len(checks),checks=checks,new_optimizer_updates=0,installed=False);(ROOT/'training/reports/interval-baselines-v110-verification.json').write_text(json.dumps(out,indent=2)+'\n');print('Verified reloaded count model and',len(checks),'raw replay cases')
if __name__=='__main__':main()
