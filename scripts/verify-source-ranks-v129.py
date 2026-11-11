#!/usr/bin/env python3
"""Unbatched ranking replay from alternate full optimizer checkpoint archives."""
import gzip,hashlib,importlib.util,io,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.register_written_attack import RegisterWrittenModel,batch

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);s=importlib.util.spec_from_file_location('verify_rank129base',ROOT/'scripts/train-vocal-expansion-v128.py');t=importlib.util.module_from_spec(s);s.loader.exec_module(t);rows,_,_,_,_,views,_,_,_,_,_,ds,ws,_,_=t.setup();file=ROOT/'training/reports/source-ranks-v129.json';r=json.loads(file.read_text());training=ROOT/'training/reports/vocal-expansion-v128-training.json';assert hashlib.sha256(training.read_bytes()).hexdigest()==r['training_report_sha256'];source=json.loads(training.read_text());p=json.loads((ROOT/'training/reports/optimizer-conflict-v129-protocol.json').read_text());ids=p['rare_exit_indices']+p['legitimate_repeat_indices'];dv={v:i for i,v in enumerate(ds)};wv={v:i for i,v in enumerate(ws)};assert len(r['results'])==12;verified=0;maximum_error=0.
 with torch.no_grad():
  for result in r['results']:
   arm=next(a for a in source['results'] if (a['seed'],a['variant'])==(result['seed'],result['variant']));point=next(a for a in arm['curve'] if a['updates']==result['updates']);assert result['weight_path']==point['weight_path'] and result['weight_sha256']==point['weight_sha256'];raw=gzip.decompress((ROOT/point['resume_archive']).read_bytes());assert hashlib.sha256(raw).hexdigest()==point['resume_uncompressed_sha256'];cp=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False);m=RegisterWrittenModel(len(ds),len(ws));m.load_state_dict(cp['model']);m.eval();assert [d['record_index'] for d in result['details']]==ids
   for i,d in zip(ids,result['details']):
    x,n,y,anchor=batch(rows,[i],views,dv,wv);z=m(x,n)[0][0];cl=torch.arange(255);z=z.masked_fill((anchor[0]+cl-127<0)|(anchor[0]+cl-127>127),-1e9);prob=z.softmax(-1);target=int(y[0,0]);assert d['target_delta']==target-127 and d['mode_delta']==int(z.argmax())-127 and d['target_rank']==1+int((z>z[target]).sum())
    for actual,expected in [(float(prob[target]),d['target_probability']),(float(prob[127]),d['repeat_probability']),(float(z[target]-z[127]),d['target_minus_repeat_logit'])]:maximum_error=max(maximum_error,abs(actual-expected));assert abs(actual-expected)<1e-5
    for entry in d['top5']:assert abs(float(prob[entry['delta']+127])-entry['probability'])<1e-5
    verified+=1
 (ROOT/'training/reports/source-ranks-v129-verification.json').write_text(json.dumps(dict(all_checks_passed=True,ranking_report_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),unbatched_source_replays=verified,maximum_scalar_error=maximum_error,permanent_training_updates=0,installed=False),indent=2)+'\n')
if __name__=='__main__':main()
