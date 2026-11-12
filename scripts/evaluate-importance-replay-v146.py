#!/usr/bin/env python3
"""Conditional source-transition and raw-generation comparison after replay training."""
import gzip,hashlib,importlib.util,json,sys
from fractions import Fraction
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.relative_pitch_code import RelativePitchCodeModel
from training.relative_written_attack import masked_heads
from training.genuine_context_suffix import suffix_batch

def mod(name,path):
 s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def sha(b):return hashlib.sha256(b).hexdigest()
def measures(groups):
 def confusion(pos,neg,predict):
  tp=groups.get(pos,{}).get(predict,0);fp=sum(groups.get(n,{}).get(predict,0) for n in neg);n=groups.get(pos,{}).get('n',0)
  return dict(true_positive=tp,false_positive=fp,false_negative=n-tp,positive_source_cases=n,precision=tp/(tp+fp) if tp+fp else None,recall=tp/n if n else None)
 return dict(positive_wait=confusion('positive_wait',['no_wait'],'predicted_positive_wait'),duration_change=confusion('duration_changed',['duration_retained'],'predicted_duration_change'),reverse=confusion('direction_reverse',['direction_continue','direction_to_repeat'],'predicted_reverse'),unknown_targets=groups['all']['unknown_targets'],scope='Category classification against one written continuation. Timing confusion on reused_source includes unsupported UNKNOWNtargets as recorded; only old_validation has all timing supported. More category changes are not necessarily better music.')

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 p=ROOT/'training/reports/importance-replay-v146-training.json';r=json.loads(p.read_text());assert r['complete'];control_path=ROOT/r['protocol']['matched_control_path'];assert sha(control_path.read_bytes())==r['protocol']['matched_control_sha256'];control=json.loads(control_path.read_text());baseline_path=ROOT/r['protocol']['comparison_evaluation_path'];baseline=json.loads(baseline_path.read_text());assert sha(baseline_path.read_bytes())==r['protocol']['comparison_evaluation_sha256']
 data=mod('data_eval146','scripts/train-prefix-memory-v131.py');rows,_,_,val,_,views,_,_,_,_,_,nd,nw,hashes,_=data.setup();assert hashes==r['protocol']['source_hashes']
 fr,_,fv,_,_=mod('fresh_eval146','scripts/evaluate-future-attacks-v113.py').prepare();audit=mod('aggregate146','scripts/audit-conditional-changes-v143.py');dv={s:i for i,s in enumerate(nd)};wv={s:i for i,s in enumerate(nw)}
 sources={'old_validation':(rows,views,val),'reused_source':(fr,fv,list(range(len(fr)))),'train_silence':(rows,views,r['protocol']['silence_indices']),'train_duration_changes':(rows,views,r['protocol']['duration_change_indices'])};results=[];raw_cases=[]
 for a in r['results']:
  point=a['curve'][-1];weights=ROOT/point['weight_path'];assert sha(weights.read_bytes())==point['weight_sha256'];model=RelativePitchCodeModel(len(nd),len(nw),'wide');model.load_state_dict(load_file(str(weights)));model.eval()
  for name,(data,features,ids) in sources.items():
   for length in [1,8,64]:
    records=[]
    with torch.no_grad():
     for start in range(0,len(ids),128):
      chunk=ids[start:start+128];x,n,y,anchors=suffix_batch(data,chunk,features,[length]*len(chunk),dv,wv);heads=masked_heads(model,x,n,anchors,'relative');pred=torch.stack([h.argmax(-1) for h in heads],-1).tolist();probs=torch.stack([h.softmax(-1).gather(1,y[:,k,None]).squeeze(1) for k,h in enumerate(heads)],-1).tolist();records.extend([i,u,v,w] for i,u,v,w in zip(chunk,pred,y.tolist(),probs))
    groups=audit.aggregate(records,data,nd,nw);item=dict(seed=a['seed'],cohort=name,length=length,treatment_groups=groups,treatment_measures=measures(groups));raw_cases.append(dict(seed=a['seed'],cohort=name,length=length,records=records))
    if name in ('old_validation','reused_source'):
     ref=next(v for v in baseline['conditional_results'] if v['seed']==a['seed'] and v['cohort']==name and v['length']==length);item.update(control_groups=ref['treatment_groups'],control_measures=measures(ref['treatment_groups']))
    results.append(item)
   print('EVALUATED',a['seed'],name,flush=True)
 paired=[]
 for a in r['results']:
  c=next(b for b in control['results'] if b['seed']==a['seed'])
  for x,y in zip(a['curve'],c['curve']):
   assert x['updates']==y['updates'] and x['schedule_sha256']==y['schedule_sha256'] and x['input_schedule_sha256']==y['input_schedule_sha256']
   paired.append(dict(seed=a['seed'],updates=x['updates'],control_summary96=y['summary96'],treatment_summary96=x['summary96'],control_cold_summary96=y['cold_summary96'],treatment_cold_summary96=x['cold_summary96']))
 raw=json.dumps(raw_cases,separators=(',',':')).encode();path=ROOT/'training/research-archives/importance-replay-v146/conditional-source-records.json.gz';path.write_bytes(gzip.compress(raw,mtime=0))
 out=dict(training_sha256=sha(p.read_bytes()),baseline_v144_sha256=sha(baseline_path.read_bytes()),conditional_results=results,all_milestone_raw_generation=paired,conditional_raw_path=str(path.relative_to(ROOT)),conditional_raw_sha256=sha(path.read_bytes()),conditional_raw_uncompressed_sha256=sha(raw),scope='Both seeds, all prescribed context lengths. Same reused source assays, not fresh musicality evaluation or source admission. Genuine source labels only; no generated-history training target. Runtime decoder unchanged. Event prior shift means probabilities are not natural-prevalence or aesthetic scores.',music_quality_verified=False,installed=False)
 (ROOT/'training/reports/importance-replay-v146-evaluation.json').write_text(json.dumps(out,indent=2)+'\n')
 for v in results:
  if v['cohort']=='old_validation' and v['length']==64:print('VALIDATION',v['seed'],v['treatment_measures'],flush=True)
if __name__=='__main__':main()
