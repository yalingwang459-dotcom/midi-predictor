#!/usr/bin/env python3
"""Teacher-forced causal-context diagnostic, not a new model or phrase labels."""
import gzip,hashlib,importlib.util,json,sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.relative_pitch_code import RelativePitchCodeModel
from training.relative_written_attack import masked_heads
from training.genuine_context_suffix import suffix_batch

def sha(b):return hashlib.sha256(b).hexdigest()
def mod(name,path):
 s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def categories(row):
 last=row['observed'][-1];target=row['target'];p=[t['pitch'] for t in row['observed'] if t['pitch'] is not None];delta=target['pitch']-p[-1]
 direction=(p[-1]>p[-2])-(p[-1]<p[-2]) if len(p)>1 else 0
 wait=sum((Fraction(t['written_duration_quarters']) for t in row['target_intervening_timing']),Fraction(0))
 return ['all','duration_changed' if Fraction(target['written_duration_quarters'])!=Fraction(last['written_duration_quarters']) else 'duration_retained','positive_wait' if wait>0 else 'no_wait','same_pitch' if delta==0 else 'one_two_semitone' if abs(delta)<=2 else 'larger_interval']+(['direction_reverse' if delta*direction<0 else 'direction_continue' if delta*direction>0 else 'direction_to_repeat'] if direction else [])

def aggregate(records,rows,nd,nw):
 groups={}
 for record in records:
  i,pred,target,probs=record;row=rows[i];last=row['observed'][-1];p=[t['pitch'] for t in row['observed'] if t['pitch'] is not None];direction=(p[-1]>p[-2])-(p[-1]<p[-2]) if len(p)>1 else 0
  for cat in categories(row):
   g=groups.setdefault(cat,dict(n=0,correct=[0]*4,target_probability_sum=[0.]*4,unknown_targets=[0]*4,predicted_duration_change=0,predicted_positive_wait=0,predicted_reverse=0,predicted_larger_interval=0))
   g['n']+=1
   for k in range(4):
    g['correct'][k]+=pred[k]==target[k];g['target_probability_sum'][k]+=probs[k];g['unknown_targets'][k]+=k>=2 and target[k]==0
   g['predicted_duration_change']+=pred[2]>0 and Fraction(nd[pred[2]])!=Fraction(last['written_duration_quarters'])
   g['predicted_positive_wait']+=pred[3]>0 and Fraction(nw[pred[3]])>0
   g['predicted_reverse']+=(pred[0]-127)*direction<0;g['predicted_larger_interval']+=abs(pred[0]-127)>2
 return groups

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 rows,old,horn,val,new,views,_,_,_,_,_,nd,nw,hashes,vocals=mod('data143','scripts/train-prefix-memory-v131.py').setup()
 fr,_,fv,_,_=mod('fresh143','scripts/evaluate-future-attacks-v113.py').prepare()
 sources={'train_old':(rows,views,old),'train_horn':(rows,views,horn),'train_complete':(rows,views,new),'train_purcell':(rows,views,vocals),'old_validation':(rows,views,val),'reused_source':(fr,fv,list(range(len(fr))))}
 files=[ROOT/f'training/reports/{name}-training.json' for name in ['context-suffix-v140','timing-loss-v142']];reports=[json.loads(f.read_text()) for f in files];assert all(r['complete'] and r['protocol']['source_hashes']==hashes for r in reports)
 archive=ROOT/'training/research-archives/conditional-changes-v143';archive.mkdir(exist_ok=False)
 protocol=dict(experiment='v143 real-source conditional change and visible-history audit',models=[dict(arm=name,seed=a['seed'],weight_path=a['curve'][-1]['weight_path'],weight_sha256=a['curve'][-1]['weight_sha256']) for name,r in zip(['suffix_control','timing_weight'],reports) for a in r['results']],lengths=[1,8,64],source_hashes=hashes,report_hashes={str(f.relative_to(ROOT)):sha(f.read_bytes()) for f in files},cohorts={name:len(t[2]) for name,t in sources.items()},scope='Read-only all final seeds of two prior arms on all TRAIN/old validation/reused source positions. Real unchanged source suffixes ending at same observed anchor and preserving known clock. Truncation with same genuine future label is a conditional diagnostic, not a unique artistic answer. Categories describe actual source transitions, not phrase/cadence/quality labels. No generated context receives a source future. No optimizer, new source, runtime policy or installed model changes.',limits='TRAIN fit, reused validation, overlapping positions and accompanied lines are not independent solo-phrase or cross-style evaluation. True next labels only enter metrics. Context ablation does not prove sole cause of rollout collapse. No desired quota for leaps, rests or rhythm diversity.',installed=False,optimizer_updates=0)
 path=ROOT/'training/reports/conditional-changes-v143-protocol.json';assert not path.exists();path.write_text(json.dumps(protocol,indent=2)+'\n')
 dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)};results=[]
 for model_info in protocol['models']:
  p=ROOT/model_info['weight_path'];assert sha(p.read_bytes())==model_info['weight_sha256'];model=RelativePitchCodeModel(len(nd),len(nw),'wide');model.load_state_dict(load_file(str(p)));model.eval()
  for name,(data,features,ids) in sources.items():
   for length in protocol['lengths']:
    records=[]
    with torch.no_grad():
     for start in range(0,len(ids),128):
      chunk=ids[start:start+128];x,n,y,anchors=suffix_batch(data,chunk,features,[length]*len(chunk),dv,wv);heads=masked_heads(model,x,n,anchors,'relative');pred=torch.stack([h.argmax(-1) for h in heads],-1).tolist();probs=torch.stack([h.softmax(-1).gather(1,y[:,k,None]).squeeze(1) for k,h in enumerate(heads)],-1).tolist()
      records.extend([i,a,b,c] for i,a,b,c in zip(chunk,pred,y.tolist(),probs))
    groups=aggregate(records,data,nd,nw)
    if length==64 and name in ('old_validation','reused_source'):
     report=reports[0 if model_info['arm']=='suffix_control' else 1];point=next(a for a in report['results'] if a['seed']==model_info['seed'])['curve'][-1];ref=point['old_validation' if name=='old_validation' else 'reserved_source'];g=groups['all']
     assert [v/g['n'] for v in g['correct']]==[ref[k] for k in ['pitch_accuracy','role_accuracy','duration_accuracy','wait_accuracy']]
    raw=json.dumps(records,separators=(',',':')).encode();out=archive/f'{model_info["arm"]}-seed{model_info["seed"]}-{name}-length{length}.json.gz';out.write_bytes(gzip.compress(raw,mtime=0))
    results.append(dict(arm=model_info['arm'],seed=model_info['seed'],cohort=name,length=length,groups=groups,raw_path=str(out.relative_to(ROOT)),raw_sha256=sha(out.read_bytes()),raw_uncompressed_sha256=sha(raw)))
   print('AUDITED',model_info['arm'],model_info['seed'],name,len(ids),flush=True)
 (ROOT/'training/reports/conditional-changes-v143.json').write_text(json.dumps(dict(protocol=protocol,results=results,complete=True,music_quality_verified=False,installed=False),indent=2)+'\n')
if __name__=='__main__':main()
