#!/usr/bin/env python3
"""Independent source labels, regrouping and saved-model batch replays."""
import gzip,hashlib,importlib.util,json,sys
from fractions import Fraction
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.relative_pitch_code import RelativePitchCodeModel
from training.relative_written_attack import masked_heads
from training.register_written_attack import batch

def mod(name,path):
 s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def digest(b):return hashlib.sha256(b).hexdigest()
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 path=ROOT/'training/reports/conditional-changes-v143.json';report=json.loads(path.read_text());assert report['complete'];protocol=report['protocol'];assert protocol==json.loads((ROOT/'training/reports/conditional-changes-v143-protocol.json').read_text())
 rows,old,horn,val,new,views,_,_,_,_,_,nd,nw,hashes,vocals=mod('verify_data143','scripts/train-prefix-memory-v131.py').setup();assert hashes==protocol['source_hashes']
 fr,_,fv,_,_=mod('verify_fresh143','scripts/evaluate-future-attacks-v113.py').prepare()
 source={'train_old':(rows,views,old),'train_horn':(rows,views,horn),'train_complete':(rows,views,new),'train_purcell':(rows,views,vocals),'old_validation':(rows,views,val),'reused_source':(fr,fv,list(range(len(fr))))}
 manual=mod('manual_suffix143','scripts/verify-timing-loss-v142.py').independent_suffix_batch
 dv={s:i for i,s in enumerate(nd)};wv={s:i for i,s in enumerate(nw)};model_cache={};checked=queries=0
 assert len(report['results'])==4*6*3
 for item in report['results']:
  model_key=(item['arm'],item['seed']);info=next(i for i in protocol['models'] if (i['arm'],i['seed'])==model_key)
  if model_key not in model_cache:
   p=ROOT/info['weight_path'];assert digest(p.read_bytes())==info['weight_sha256'];model=RelativePitchCodeModel(len(nd),len(nw),'wide');model.load_state_dict(load_file(str(p)));model.eval();model_cache[model_key]=model
  model=model_cache[model_key];data,features,ids=source[item['cohort']];compressed=(ROOT/item['raw_path']).read_bytes();assert digest(compressed)==item['raw_sha256'];raw=gzip.decompress(compressed);assert digest(raw)==item['raw_uncompressed_sha256'];records=json.loads(raw);assert [r[0] for r in records]==ids
  groups={}
  for at in range(0,len(ids),128):
   chunk=ids[at:at+128];_,_,gold,_=batch(data,chunk,features,dv,wv)
   for r,target in zip(records[at:at+128],gold.tolist()):
    i,pred,label,prob=r;assert label==target and all(0<=p<=1 for p in prob);row=data[i];last=row['observed'][-1];ps=[t['pitch'] for t in row['observed'] if t['pitch'] is not None];interval=label[0]-127;direction=0 if len(ps)<2 else (ps[-1]>ps[-2])-(ps[-1]<ps[-2]);silence=sum(Fraction(t['written_duration_quarters']) for t in row['target_intervening_timing']);changed=Fraction(row['target']['written_duration_quarters'])!=Fraction(last['written_duration_quarters'])
    labels=['all',('duration_changed' if changed else 'duration_retained'),('positive_wait' if silence else 'no_wait'),('same_pitch' if interval==0 else 'one_two_semitone' if abs(interval) in (1,2) else 'larger_interval')]
    if direction:labels.append('direction_reverse' if interval*direction<0 else 'direction_continue' if interval*direction>0 else 'direction_to_repeat')
    for name in labels:
     g=groups.setdefault(name,dict(n=0,correct=[0]*4,target_probability_sum=[0.]*4,unknown_targets=[0]*4,predicted_duration_change=0,predicted_positive_wait=0,predicted_reverse=0,predicted_larger_interval=0));g['n']+=1
     for h in range(4):g['correct'][h]+=int(pred[h]==label[h]);g['target_probability_sum'][h]+=prob[h];g['unknown_targets'][h]+=int(h>=2 and label[h]==0)
     g['predicted_duration_change']+=int(pred[2]!=0 and Fraction(nd[pred[2]])!=Fraction(last['written_duration_quarters']));g['predicted_positive_wait']+=int(pred[3]!=0 and Fraction(nw[pred[3]])>0);g['predicted_reverse']+=int(direction*(pred[0]-127)<0);g['predicted_larger_interval']+=int(abs(pred[0]-127)>2)
  assert groups==item['groups'];checked+=len(records)
  # Same first/last original batch dimensions: exact probabilities, no floating-point tolerance relaxation.
  for start in sorted({0,((len(ids)-1)//128)*128}):
   chunk=ids[start:start+128]
   with torch.no_grad():
    x,n,y,anchors=manual(data,chunk,features,[item['length']]*len(chunk),dv,wv);heads=masked_heads(model,x,n,anchors,'relative');pred=torch.stack([h.argmax(-1) for h in heads],-1).tolist();probs=torch.stack([log.softmax(-1).gather(1,y[:,k,None]).squeeze(1) for k,log in enumerate(heads)],-1).tolist()
   assert pred==[r[1] for r in records[start:start+128]] and probs==[r[3] for r in records[start:start+128]];queries+=len(chunk)
  print('VERIFIED',item['arm'],item['seed'],item['cohort'],item['length'],flush=True)
 out=dict(all_checks_passed=True,report_sha256=digest(path.read_bytes()),raw_records_independently_regrouped=checked,source_labels_independently_checked=checked,cold_batch_prediction_and_probability_replays=queries,scope='All raw decision/label/probability aggregates and membership independently reconstructed. First/last original batch for every model/cohort/context replayed with independent suffix feature construction; exact probabilities required. No optimizer or music quality approval.',installed=False)
 (ROOT/'training/reports/conditional-changes-v143-verification.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
