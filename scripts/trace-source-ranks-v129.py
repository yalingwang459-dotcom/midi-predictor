#!/usr/bin/env python3
"""Posthoc TRAIN-source ranking at every pre-existing v128fixed milestone."""
import hashlib,importlib.util,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.register_written_attack import RegisterWrittenModel,batch

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);s=importlib.util.spec_from_file_location('ranks129base',ROOT/'scripts/train-vocal-expansion-v128.py');t=importlib.util.module_from_spec(s);s.loader.exec_module(t);rows,_,_,_,_,views,_,_,_,_,_,ds,ws,_,_=t.setup();p=json.loads((ROOT/'training/reports/optimizer-conflict-v129-protocol.json').read_text());ids=p['rare_exit_indices']+p['legitimate_repeat_indices'];dv={v:i for i,v in enumerate(ds)};wv={v:i for i,v in enumerate(ws)};training=ROOT/'training/reports/vocal-expansion-v128-training.json';r=json.loads(training.read_text());assert hashlib.sha256(training.read_bytes()).hexdigest()==p['training_report_sha256'];results=[]
 with torch.no_grad():
  for arm in r['results']:
   for point in arm['curve']:
    path=ROOT/point['weight_path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==point['weight_sha256'];m=RegisterWrittenModel(len(ds),len(ws));m.load_state_dict(load_file(str(path)));m.eval();x,n,y,anchors=batch(rows,ids,views,dv,wv);z=m(x,n)[0];cl=torch.arange(255)[None,:];z=z.masked_fill((anchors[:,None]+cl-127<0)|(anchors[:,None]+cl-127>127),-1e9);prob=z.softmax(-1);details=[]
    for j,i in enumerate(ids):
     target=int(y[j,0]);order=z[j].argsort(descending=True)[:5].tolist();details.append(dict(record_index=i,target_delta=target-127,mode_delta=int(z[j].argmax())-127,target_rank=1+int((z[j]>z[j,target]).sum()),target_probability=float(prob[j,target]),repeat_probability=float(prob[j,127]),target_minus_repeat_logit=float(z[j,target]-z[j,127]),top5=[dict(delta=c-127,probability=float(prob[j,c])) for c in order]))
    results.append(dict(seed=arm['seed'],variant=arm['variant'],updates=point['updates'],weight_path=point['weight_path'],weight_sha256=point['weight_sha256'],details=details))
 (ROOT/'training/reports/source-ranks-v129.json').write_text(json.dumps(dict(scope='Posthoc descriptive TRAIN-source ranks, all pre-existing0/256/512points and both seeds/arms. Not preregistered independent evidence, no checkpoint selection or training. Target is used after inference only to identify its rank.',training_report_sha256=p['training_report_sha256'],results=results,permanent_training_updates=0,installed=False),indent=2)+'\n')
 for a in results:
  if a['variant']=='plus_purcell':print(a['seed'],a['updates'],[(d['target_rank'],round(d['target_probability'],3),round(d['repeat_probability'],3)) for d in a['details'][:4]])
if __name__=='__main__':main()
