#!/usr/bin/env python3
"""Verify matched controls, frozen replays and train-mode auxiliary baselines."""
import gzip,hashlib,importlib.util,json,sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from safetensors.torch import load_file
from training.multihorizon_written import MultiHorizonWrittenModel,future_targets,physical_mask,HORIZONS
from training.relative_written_attack import representation_features
ROOT=Path(__file__).resolve().parents[1]
def main():
 spec=importlib.util.spec_from_file_location('v93',ROOT/'scripts/train-multihorizon-attacks-v93.py');helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper);base=helper.load_helper('v92',ROOT/'scripts/train-relative-attacks-v92.py');torch.set_num_threads(1)
 path=ROOT/'training/reports/multihorizon-attacks-v93-training.json';r=json.loads(path.read_text());p=r['protocol'];prior=json.loads((ROOT/'training/reports/relative-attacks-v92-training.json').read_text());rows=[json.loads(s) for s in gzip.decompress((ROOT/'training/research-archives/spacing-events-v90/review-records.jsonl.gz').read_bytes()).splitlines()];future=future_targets(rows);train=[i for i,x in enumerate(rows) if x['canonical_work'] in p['train_work_groups']];val=[i for i,x in enumerate(rows) if x['canonical_work'] in p['validation_work_groups']];dv={v:i for i,v in enumerate(p['durations'])};wv={v:i for i,v in enumerate(p['waits'])};views=[representation_features(x['observed'],'relative') for x in rows];baseline={}
 for j,h in enumerate(HORIZONS):
  counts=Counter(future[i][0][j] for i in train if future[i][1][j]);label=counts.most_common(1)[0][0];valid=[i for i in val if future[i][1][j]];baseline[str(h)]=dict(train_mode_interval=label-127,validation_n=len(valid),validation_accuracy=sum(future[i][0][j]==label for i in valid)/len(valid))
 for m in r['results']:
  file=ROOT/m['weight_path'];assert hashlib.sha256(file.read_bytes()).hexdigest()==m['weight_sha256'];state=load_file(str(file));net=MultiHorizonWrittenModel(len(p['durations']),len(p['waits']));net.load_state_dict(state);net.eval();assert hashlib.sha256(gzip.decompress((ROOT/m['resume_archive']).read_bytes())).hexdigest()==m['resume_uncompressed_sha256']
  if m['variant']=='next_only':
   old=next(x for x in prior['results'] if x['seed']==m['seed'] and x['variant']=='relative_full');original=load_file(str(ROOT/old['weight_path']));assert all(torch.equal(state[k],v) for k,v in original.items());assert m['validation']==old['validation'];assert [c['events'] for c in m['rollouts']]==[c['events'] for c in old['rollouts']];m['control_bitwise_equal_to_v92']=True
  for k in [0,10,20]:
   item=p['roster'][k];row=next(x for x in rows if all(x[key]==value for key,value in item.items()));assert base.rollout(net,row['observed'],p['durations'],p['waits'],'relative')['events']==m['rollouts'][k]['events']
  distributions={str(h):Counter() for h in HORIZONS}
  with torch.no_grad():
   for at in range(0,len(val),p['batch']):
    ids=val[at:at+p['batch']];x,n,y,anchors=base.batch(rows,ids,views,dv,wv,'relative');_,z=net.forward_with_future(x,n)
    for j,h in enumerate(HORIZONS):
     pred=physical_mask(z[j],anchors).argmax(-1).tolist();distributions[str(h)].update(v-127 for v,i in zip(pred,ids) if future[i][1][j])
  m['auxiliary_prediction_interval_counts']={h:dict(counts) for h,counts in distributions.items()}
 r['auxiliary_train_mode_baselines']=baseline;r['verification']=dict(weight_and_resume_hashes_verified=True,exact_frozen_case_replays=12,next_only_controls_bitwise_equal_to_v92=True);path.write_text(json.dumps(r,indent=2)+'\n');print('baseline',baseline)
 for m in r['results']:
  if m['variant']=='multihorizon':print(m['seed'],m['auxiliary_prediction_interval_counts'])
if __name__=='__main__':main()
