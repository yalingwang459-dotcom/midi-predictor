#!/usr/bin/env python3
"""Original decoder replays and single-context checks complement deterministic audit rerun."""
import gzip,hashlib,importlib.util,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.residual_prefix_memory import ResidualPrefixModel
from training.register_written_attack import batch,rollout
from training.source_motion_categories import observed_motion

def mod(name,path):
 s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 audit=mod('audit_verify134','scripts/audit-frozen-residuals-v134.py');manifestfile=ROOT/'training/reports/frozen-residuals-v134.json';manifest=json.loads(manifestfile.read_text());raw=gzip.decompress((ROOT/manifest['archive_path']).read_bytes());assert sha(raw)==manifest['uncompressed_sha256'];r=json.loads(raw)
 log=(ROOT/'training/research-archives/frozen-residuals-v134/second-process.log').read_text();assert 'ALL RECORDS EXACT SECOND-PROCESS REPLAY 96112 11520' in log
 data=mod('source_verify134','scripts/train-prefix-memory-v131.py');rows,old,horn,val,new,views,_,_,_,ds,ws,nd,nw,hashes,vocals=data.setup();assert hashes==r['protocol']['source_hashes']
 fresh=mod('fresh_verify134','scripts/evaluate-future-attacks-v113.py');fr,rr,fv,ft,fs=fresh.prepare();source_ids=sorted(set([ids[k] for ids in (old,horn,new,vocals) for k in (0,-1)]+[i for i in vocals if observed_motion(rows[i]['observed'])['equal_attacks']>=8]))
 dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)};cold=single=0;largest=0.
 with torch.inference_mode():
  for arm in r['results']:
   path=ROOT/arm['weight_path'];assert sha(path.read_bytes())==arm['weight_sha256'];model=ResidualPrefixModel(len(nd),len(nw),'history');model.load_state_dict(load_file(str(path)));model.eval()
   native=next(a for a in json.loads((ROOT/('training/reports/frozen-prefix-v133-training.json' if arm['variant']=='frozen' else 'training/reports/prefix-memory-v131-training.json')).read_text())['results'] if a['seed']==arm['seed'] and (arm['variant']=='frozen' or a['variant']=='history'))['curve'][-1]['cases96']
   for k in (0,10,20):
    i=rr[k]['record_index'];out=rollout(model,fr[i],ft[i],fs[i],nd,nw,True,96);assert out['events']==native[k]['events'] and out['stopped']==native[k]['stopped'];cold+=1
   for rs,vs,ids,details in ((rows,views,source_ids,{d['record_index']:d for d in arm['source_details']}),(fr,fv,[0,10,20],{d['record_index']:d for d in arm['reserved_source_details']})):
    for i in ids:
     x,n,y,anchor=batch(rs,[i],vs,dv,wv);d=audit.detail(model(x,n)[0][0],int(anchor[0]),observed_motion(rs[i]['observed']));stored=details[i];assert d['mode_delta']==stored['mode_delta'] and stored['target_delta']==int(y[0,0])-127
     for key in ('repeat_probability','mode_probability','top2_logit_margin','best_nonrepeat_probability'):
      error=abs(d[key]-stored[key]);largest=max(largest,error);assert error<=1e-5
     single+=1
   print('VERIFIED',arm['seed'],arm['variant'],flush=True)
 out=dict(all_checks_passed=True,report_sha256=sha(manifestfile.read_bytes()),archive_uncompressed_sha256=manifest['uncompressed_sha256'],all_source_conditional_records_second_process=96112,all_generated_conditional_records_second_process=11520,original_decoder96_replays=cold,single_context_source_checks=single,largest_batched_single_probability_or_margin_difference=largest,optimizer_updates=0,installed=False,scope='Full deterministic same-implementation second-process replay plus cold original decoder and single-context versus128batch source checks. Not independent implementation of every probability, no optimizer replay or musicality approval.')
 (ROOT/'training/reports/frozen-residuals-v134-verification.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
