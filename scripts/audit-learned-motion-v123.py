#!/usr/bin/env python3
"""Frozen TRAIN-only turn and equal-pitch exit learning audit, no output changes."""
import gzip,hashlib,importlib.util,json,sys
from collections import Counter,defaultdict
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.register_written_attack import RegisterWrittenModel,batch
from training.relative_written_attack import masked_heads
from training.source_motion_categories import observed_motion,motion_category

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def setup():
 s=importlib.util.spec_from_file_location('motion123base',ROOT/'scripts/train-complete-expansion-v121.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m.setup()
def summarize(details,ids,thresholds,equal_thresholds):
 out={}
 for family,thresholds in [('direction',thresholds),('equal',equal_thresholds)]:
  out[family]={}
  for threshold in thresholds:
   selected=[details[i] for i in ids if details[i]['motion']['step_intervals' if family=='direction' else 'equal_attacks']>=threshold];actual=Counter();pred=Counter();conf=Counter();mass=Counter();groupwinner=Counter();disagreement=0
   for d in selected:
    if family=='direction':
     truth=motion_category(d['target_delta'],d['motion']['direction']);mode=motion_category(d['mode_delta'],d['motion']['direction']);prob=d['direction_mass']
    else:truth='repeat' if d['target_delta']==0 else 'exit';mode='repeat' if d['mode_delta']==0 else 'exit';prob=d['equal_mass']
    actual[truth]+=1;pred[mode]+=1;conf[truth+' -> '+mode]+=1
    for k,v in prob.items():mass[k]+=v
    winner=max(prob,key=prob.get);groupwinner[winner]+=1;disagreement+=winner!=mode
   n=len(selected);out[family][str(threshold)]=dict(n=n,actual=dict(actual),pitch_mode_categories=dict(pred),confusion=dict(conf),mean_category_probability={k:v/n for k,v in mass.items()} if n else {},largest_probability_group_counts=dict(groupwinner),single_pitch_mode_differs_from_largest_group=disagreement)
 return out

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);rows,old,horn,_,new,views,_,_,_,_,_,ds,ws,sourcehashes=setup();cohorts=dict(old=old,horn=horn,complete=new);ids=old+horn+new;assert len(ids)==21933 and len(set(ids))==21933;training=ROOT/'training/reports/complete-expansion-v121-training.json';r=json.loads(training.read_text());assert r['complete'];models=[{k:a[k] for k in ['seed','variant','weight_path','weight_sha256']} for a in r['results']];protocol=dict(experiment='v123 TRAIN-pool source-fed motion/exit learning audit',training_report_sha256=sha(training),models=models,source_hashes=sourcehashes,source_positions={k:len(v) for k,v in cohorts.items()},step_tail_thresholds=[2,4,8,16],equal_attack_thresholds=[2,3,4,8,16],input='Only actual observed source events, true observed clock, adjacent/register features. Targets used for diagnostic labels after inference only.',categories='Direction: opposite sign; same pitch; same-direction1/2semitones; same-directionlarger. Equal-tail: repeat vs exit. Exhaustive probability sums over original physical-MIDI-masked pitch softmax; argmax unchanged.',scope='Old/horn cohorts consumed by both v121 arms; complete cohort consumed by expanded only and is source-candidate transfer for control, not control training fit. No validation/reserved rows used.',decision='Diagnostic probability groups are never an alternate decoder, reranker or forced turn. No cutoff fitting, training, heldout reweighting or model promotion.',optimizer_updates=0,installed=False);pf=ROOT/'training/reports/learned-motion-v123-protocol.json';assert not pf.exists() or json.loads(pf.read_text())==protocol;pf.write_text(json.dumps(protocol,indent=2)+'\n');dv={v:i for i,v in enumerate(ds)};wv={v:i for i,v in enumerate(ws)};outputs=[]
 for arm in models:
  path=ROOT/arm['weight_path'];assert sha(path)==arm['weight_sha256'];m=RegisterWrittenModel(len(ds),len(ws));m.load_state_dict(load_file(str(path)));m.eval();details={}
  with torch.no_grad():
   for start in range(0,len(ids),128):
    selected=ids[start:start+128];x,n,y,anchor=batch(rows,selected,views,dv,wv);z=masked_heads(m,x,n,anchor,'relative')[0];probs=z.softmax(-1);modes=z.argmax(-1)-127
    for j,i in enumerate(selected):
     row=rows[i];state=observed_motion(row['observed']);mass=defaultdict(float)
     if state['direction']:
      for c in range(255):mass[motion_category(c-127,state['direction'])]+=float(probs[j,c])
     repeat=float(probs[j,127]);details[i]=dict(record_index=i,work=row['canonical_work'],line=row['source_line'],source_target_event_index=row['source_target_event_index'],motion=state,target_delta=row['target']['pitch']-state['anchor'],mode_delta=int(modes[j]),direction_mass=dict(mass),equal_mass=dict(repeat=repeat,exit=1-repeat))
  output=dict(**arm,cohorts={k:summarize(details,v,protocol['step_tail_thresholds'],protocol['equal_attack_thresholds']) for k,v in cohorts.items()},details=list(details.values()));outputs.append(output);print('AUDITED',arm['seed'],arm['variant'],flush=True);assert sha(path)==arm['weight_sha256']
 raw=(json.dumps(dict(protocol_sha256=sha(pf),results=outputs,optimizer_updates=0,installed=False),indent=2)+'\n').encode();archive=ROOT/'training/research-archives/learned-motion-v123/source-fed-audit.json.gz';archive.parent.mkdir(parents=True,exist_ok=True);archive.write_bytes(gzip.compress(raw,mtime=0));compact=[{k:v for k,v in result.items() if k!='details'} for result in outputs];(ROOT/'training/reports/learned-motion-v123-audit.json').write_text(json.dumps(dict(protocol_sha256=sha(pf),results=compact,details_archive=str(archive.relative_to(ROOT)),details_uncompressed_sha256=hashlib.sha256(raw).hexdigest(),optimizer_updates=0,installed=False),indent=2)+'\n')
if __name__=='__main__':main()
