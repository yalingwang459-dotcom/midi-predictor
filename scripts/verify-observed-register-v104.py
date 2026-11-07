#!/usr/bin/env python3
"""Reload all register snapshots; independently replay predictions and compare inputs."""
import importlib.util,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training.register_written_attack import RegisterWrittenModel,batch,rollout

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);spec=importlib.util.spec_from_file_location('v104',ROOT/'scripts/train-observed-register-v104.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);base,old,p,rows,train,val,views,timings,states,roster=m.setup();durations,waits=p['durations'],p['waits'];dv={v:i for i,v in enumerate(durations)};wv={v:i for i,v in enumerate(waits)}
 for start in range(0,len(rows),128):
  ids=list(range(start,min(start+128,len(rows))));a=batch(rows,ids,views['zero'],dv,wv);b=batch(rows,ids,views['register'],dv,wv);assert torch.equal(a[0][:,:,:8],b[0][:,:,:8]) and all(torch.equal(a[j],b[j]) for j in [1,2,3])
 r=json.loads((ROOT/'training/reports/observed-register-v104-training.json').read_text());assert r['complete'];checks=[]
 for arm in r['results']:
  for point in arm['learning_curve'][1:]:
   model=RegisterWrittenModel(len(durations),len(waits));model.load_state_dict(load_file(str(ROOT/point['weight_path'])))
   for k in [0,10,20]:
    i=roster[k];actual=rollout(model,rows[i],timings[i],states[i],durations,waits,arm['variant']=='register');assert actual=={key:point['rollouts'][k][key] for key in actual};checks.append(dict(seed=arm['seed'],variant=arm['variant'],updates=point['updates'],roster_index=k,exact=True))
 out=dict(all_checks_passed=True,source_rows_with_identical_labels_and_original_features=len(rows),saved_weight_raw_rollout_replays=len(checks),checks=checks);(ROOT/'training/reports/observed-register-v104-verification.json').write_text(json.dumps(out,indent=2)+'\n');print('Verified',len(rows),'input/target pairs and',len(checks),'saved-weight raw rollouts')
if __name__=='__main__':main()
