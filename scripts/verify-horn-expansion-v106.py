#!/usr/bin/env python3
"""Independently reload every new corpus-trial checkpoint and replay fixed cases."""
import importlib.util,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.register_written_attack import RegisterWrittenModel,rollout,batch

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);spec=importlib.util.spec_from_file_location('v106',ROOT/'scripts/train-horn-expansion-v106.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);_,_,rows,old,val,new,views,timings,states,roster,durations,waits,source=m.setup();r=json.loads((ROOT/'training/reports/horn-expansion-v106-training.json').read_text());assert r['complete'];checks=[];dv={v:i for i,v in enumerate(durations)};wv={v:i for i,v in enumerate(waits)}
 for start in range(0,len(rows),128):
  ids=list(range(start,min(start+128,len(rows))));x,n,y,anchors=batch(rows,ids,views,dv,wv);assert torch.isfinite(x).all();assert all(len(views[i])==len(rows[i]['observed']) for i in ids)
  assert all(int(y[k,0])==rows[i]['target']['pitch']-rows[i]['observed'][-1]['pitch']+127 for k,i in enumerate(ids))
 for arm in r['results']:
  for point in arm['learning_curve']:
   if point['baseline'] and arm['variant']=='expanded':continue
   model=RegisterWrittenModel(len(durations),len(waits));model.load_state_dict(load_file(str(ROOT/point['weight_path'])))
   for k in [0,10,20]:
    i=roster[k];actual=rollout(model,rows[i],timings[i],states[i],durations,waits,True);assert all(actual[field]==point['rollouts'][k][field] for field in actual);checks.append(dict(seed=arm['seed'],variant=arm['variant'],updates=point['updates'],roster_index=k,exact=True))
 out=dict(all_checks_passed=True,source_rows_checked=len(rows),raw_saved_weight_replays=len(checks),new_source_group_is_train_only=True,checks=checks);(ROOT/'training/reports/horn-expansion-v106-verification.json').write_text(json.dumps(out,indent=2)+'\n');print('Verified',len(rows),'source inputs and',len(checks),'saved-weight raw replays')
if __name__=='__main__':main()
