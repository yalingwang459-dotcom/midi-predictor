#!/usr/bin/env python3
"""All eight factorial finals, source-only control assays and descriptive interactions."""
import hashlib,importlib.util,json,sys
from collections import Counter
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.relative_pitch_code import RelativePitchCodeModel
from training.source_motion_categories import observed_motion,motion_category

def mod(name,path):
 s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 r=json.loads((ROOT/'training/reports/work-contour-v139-training.json').read_text());assert r['complete'];p=r['protocol'];refs={}
 for key,entry in p['references'].items():
  file=ROOT/entry['path'];assert hashlib.sha256(file.read_bytes()).hexdigest()==entry['sha256'];refs[key]=json.loads(file.read_text())
 data=mod('data_summary139','scripts/train-prefix-memory-v131.py');rows,old,horn,val,new,views,_,_,_,ds,ws,nd,nw,hashes,vocals=data.setup();assert hashes==p['source_hashes'];dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)}
 fit=mod('fit_summary139','scripts/fit-source-repeat-subset-v124.py');flags=mod('flags_summary139','scripts/summarize-prefix-memory-v131.py').flags
 ids=sum([p['contour_indices'][k] for k in ('old','horn','complete')],[]);assert len(ids)==262
 cells=[];paired=[]
 def cat(details):
  counts=Counter();exact=Counter()
  for d in details:
   state=observed_motion(rows[d['record_index']]['observed']);truth=motion_category(d['target_delta'],state['direction']);pred=motion_category(d['mode_delta'],state['direction']);counts[truth+' -> '+pred]+=1;exact[truth]+=d['target_delta']==d['mode_delta']
  return dict(confusion=dict(counts),exact_pitch_by_actual_category=dict(exact))
 for seed in (17,29):
  parents={name:next(a for a in ref['results'] if a['seed']==seed and (name=='balanced' or a['variant']=='wide')) for name,ref in refs.items()}
  points={name:arm['curve'][-1] for name,arm in parents.items()}
  points.update({a['variant']:a['curve'][-1] for a in r['results'] if a['seed']==seed})
  for name,point in points.items():
   if name in ('position','balanced'):
    path=ROOT/point['weight_path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==point['weight_sha256'];model=RelativePitchCodeModel(len(nd),len(nw),'wide');model.load_state_dict(load_file(str(path)));model.eval();contours=fit.subset_metrics(model,rows,ids,views,dv,wv)
   else:contours=point['contours']
   d=point['purcell_long']['details'];cell=dict(seed=seed,cell=name,summary=point['summary96'],source_exit_exact=sum(x['target_delta']==x['mode_delta'] for x in d if x['target_delta']!=0),source_repeat_exact=sum(x['mode_delta']==0 for x in d if x['target_delta']==0),source_joint_accuracy=point['purcell_long']['source_metrics']['joint_accuracy'],contour_metrics=contours['source_metrics'],contour_categories=cat(contours['details']),source_fit={k:point[k] for k in ('old_train_remainder','horn_train','complete_train','purcell','old_validation','reserved_source')})
   cells.append(cell);print('CELL',seed,name,cell['summary'],'exits',cell['source_exit_exact'],'repeats',cell['source_repeat_exact'],flush=True)
  for base,treated in [('position','position_contour'),('balanced','balanced_contour')]:
   buckets={k:dict(resolved=[],persistent=[],introduced=[],neither=[]) for k in ('same24','cycles24','bound','directional24')}
   for left,right in zip(points[base]['cases96'],points[treated]['cases96']):
    assert left['roster_index']==right['roster_index'];a,b=flags(left),flags(right)
    for key,out in buckets.items():out['persistent' if a[key] and b[key] else 'resolved' if a[key] else 'introduced' if b[key] else 'neither'].append(left['roster_index'])
   paired.append(dict(seed=seed,base=base,treated=treated,flags=buckets))
 totals={name:{key:sum(c['summary'][key] for c in cells if c['cell']==name) for key in ('n','same24','cycles','directional24','bounds','full96','unknown_stops')} for name in ('position','balanced','position_contour','balanced_contour')}
 interactions={key:(totals['balanced_contour'][key]-totals['balanced'][key])-(totals['position_contour'][key]-totals['position'][key]) for key in ('same24','cycles','directional24','bounds')}
 out=dict(scope='All eight fixed512models, four sampling procedures/two seeds. Two no-contour cells cached; four new contour trials. Interaction differences are descriptive counts on reused dependent prefixes, no p-value or universal causal claim; composed procedures change work/domain exposure by design. No model/seed/earlypoint choice, routing, or musicality certification.',cells=cells,totals=totals,descriptive_difference_of_differences=interactions,paired=paired,installed=False)
 (ROOT/'training/reports/work-contour-v139-matrix.json').write_text(json.dumps(out,indent=2)+'\n');print('TOTALS',totals,flush=True)
if __name__=='__main__':main()
