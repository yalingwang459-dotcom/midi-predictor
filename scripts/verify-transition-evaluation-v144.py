#!/usr/bin/env python3
"""Independent target/precision-recall checks and exact saved-weight source replays."""
import gzip,hashlib,importlib.util,json,sys
from fractions import Fraction
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.relative_pitch_code import RelativePitchCodeModel
from training.register_written_attack import batch
from training.relative_written_attack import masked_heads

def mod(name,path):
 s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 path=ROOT/'training/reports/transition-replay-v144-evaluation.json';r=json.loads(path.read_text());training_file=ROOT/'training/reports/transition-replay-v144-training.json';assert sha(training_file.read_bytes())==r['training_sha256'];training=json.loads(training_file.read_text())
 rows,_,_,val,_,views,_,_,_,_,_,nd,nw,hashes,_=mod('verify_eval_data144','scripts/train-prefix-memory-v131.py').setup();assert hashes==training['protocol']['source_hashes'];fr,_,fv,_,_=mod('verify_eval_fresh144','scripts/evaluate-future-attacks-v113.py').prepare()
 source={'old_validation':(rows,views,val),'reused_source':(fr,fv,list(range(len(fr)))),'train_silence':(rows,views,training['protocol']['silence_indices']),'train_duration_changes':(rows,views,training['protocol']['duration_change_indices'])}
 dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)};manual=mod('independent_eval_suffix144','scripts/verify-timing-loss-v142.py').independent_suffix_batch
 compressed=(ROOT/r['conditional_raw_path']).read_bytes();assert sha(compressed)==r['conditional_raw_sha256'];raw=gzip.decompress(compressed);assert sha(raw)==r['conditional_raw_uncompressed_sha256'];cases=json.loads(raw);assert len(cases)==24
 source_checks=replays=0;cache={}
 for c in cases:
  seed=c['seed'];data,features,ids=source[c['cohort']];assert [x[0] for x in c['records']]==ids
  target_measures=next(v for v in r['conditional_results'] if (v['seed'],v['cohort'],v['length'])==(seed,c['cohort'],c['length']))['treatment_measures'];conf={name:[0,0,0] for name in ['positive_wait','duration_change','reverse']}
  for start in range(0,len(ids),128):
   chunk=ids[start:start+128];_,_,y,_=batch(data,chunk,features,dv,wv)
   for record,target in zip(c['records'][start:start+128],y.tolist()):
    i,pred,label,prob=record;assert label==target and all(0<=v<=1 for v in prob);source_checks+=1
    if c['cohort']!='old_validation':continue
    assert label[2]>0 and label[3]>0
    last=data[i]['observed'][-1];ps=[t['pitch'] for t in data[i]['observed'] if t['pitch'] is not None];direction=0 if len(ps)<2 else (ps[-1]>ps[-2])-(ps[-1]<ps[-2])
    outcomes={'positive_wait':(Fraction(nw[label[3]])>0,pred[3]>0 and Fraction(nw[pred[3]])>0),'duration_change':(Fraction(nd[label[2]])!=Fraction(last['written_duration_quarters']),pred[2]>0 and Fraction(nd[pred[2]])!=Fraction(last['written_duration_quarters']))}
    if direction:outcomes['reverse']=((label[0]-127)*direction<0,(pred[0]-127)*direction<0)
    for name,(actual,predicted) in outcomes.items():
     conf[name][0]+=int(actual and predicted);conf[name][1]+=int(not actual and predicted);conf[name][2]+=int(actual and not predicted)
  if c['cohort']=='old_validation':
   for name,(tp,fp,fn) in conf.items():
    measured=target_measures[name];assert [measured[k] for k in ['true_positive','false_positive','false_negative']]==[tp,fp,fn];assert measured['precision']==(tp/(tp+fp) if tp+fp else None) and measured['recall']==(tp/(tp+fn) if tp+fn else None)
  if seed not in cache:
   point=next(a for a in training['results'] if a['seed']==seed)['curve'][-1];p=ROOT/point['weight_path'];assert sha(p.read_bytes())==point['weight_sha256'];model=RelativePitchCodeModel(len(nd),len(nw),'wide');model.load_state_dict(load_file(str(p)));model.eval();cache[seed]=model
  model=cache[seed]
  for start in sorted({0,((len(ids)-1)//128)*128}):
   chunk=ids[start:start+128]
   with torch.no_grad():
    x,n,y,anchors=manual(data,chunk,features,[c['length']]*len(chunk),dv,wv);heads=masked_heads(model,x,n,anchors,'relative');pred=torch.stack([h.argmax(-1) for h in heads],-1).tolist();prob=torch.stack([h.softmax(-1).gather(1,y[:,k,None]).squeeze(1) for k,h in enumerate(heads)],-1).tolist()
   assert pred==[x[1] for x in c['records'][start:start+128]] and prob==[x[3] for x in c['records'][start:start+128]];replays+=len(chunk)
  print('VERIFIED CONDITIONAL',seed,c['cohort'],c['length'],flush=True)
 out=dict(all_checks_passed=True,evaluation_sha256=sha(path.read_bytes()),source_targets_checked=source_checks,exact_saved_weight_source_queries=replays,all_old_validation_precision_recall_independently_checked=True,scope='All raw source-label vectors and cohort IDs checked, old-validation category confusion computed independently from targets/predictions, first/last original batch exact model decisions/probabilities via independent suffix construction. No UNKNOWNtiming in old-validation precision/recall. No musicality or new source approval.',installed=False)
 (ROOT/'training/reports/transition-replay-v144-evaluation-verification.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
