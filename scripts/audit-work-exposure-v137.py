#!/usr/bin/env python3
"""Exact existing versus proposed exposure; no new music or optimization."""
import hashlib,importlib.util,json,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.fixed_size_batches import full_batches
from training.work_balanced_batches import work_balanced_batches

def mod(name,path):
 s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 data=mod('data137','scripts/train-prefix-memory-v131.py');rows,old,horn,val,new,views,_,_,_,ds,ws,nd,nw,hashes,vocals=data.setup()
 p=json.loads((ROOT/'training/reports/prefix-memory-v131-training.json').read_text())['protocol'];pool=p['pool_indices']
 refpath=ROOT/'training/reports/relative-code-v136-training.json';ref=json.loads(refpath.read_text());assert ref['complete'] and hashes==ref['protocol']['source_hashes']
 fresh=mod('fresh137','scripts/evaluate-future-attacks-v113.py');fr,_,_,_,_=fresh.prepare()
 train=old+horn+new+vocals;assert len(train)==len(set(train))==22101
 assert {rows[i]['split_group'] for i in train}.isdisjoint({rows[i]['split_group'] for i in val}|{r['split_group'] for r in fr})
 sizes=Counter(rows[i]['canonical_work'] for i in new);assert dict(sizes)=={'BachJS:BWV1013':3782,'QuantzJJ:Allegro:GieddesI17':525,'GriegE:Op5:No3':119,'FosterSC:SlumberMyDarling':107}
 domain={rows[i]['canonical_work']:rows[i]['domain'] for i in new};groups={rows[i]['canonical_work']:rows[i]['split_group'] for i in new};results=[]
 for seed in (17,29):
  control=next(a for a in ref['results'] if a['seed']==seed and a['variant']=='wide');ordinary=list(zip(full_batches(old,seed,512,32),full_batches(horn,seed+100000,512,32),full_batches(new,seed+200000,512,32),full_batches(pool,seed+300000,512,16),full_batches(vocals,seed+400000,512,16)))
  proposed=list(work_balanced_batches(rows,new,seed+200000,512,32));before=Counter();after=Counter();cd=Counter();pd=Counter();full=hashlib.sha256();changed=hashlib.sha256();shared=hashlib.sha256();points={}
  for step,packed in enumerate(ordinary):
   (_,a),(_,b),(_,c),(_,d),(_,e)=packed;_,replacement=proposed[step]
   assert len(replacement)==32 and set(replacement)<=set(new)
   full.update(json.dumps(a+b+c+d+e,separators=(',',':')).encode()+b'\n');changed.update(json.dumps(a+b+replacement+d+e,separators=(',',':')).encode()+b'\n');shared.update(json.dumps(a+b+d+e,separators=(',',':')).encode()+b'\n')
   before.update(rows[i]['canonical_work'] for i in c);after.update(rows[i]['canonical_work'] for i in replacement);cd.update(rows[i]['domain'] for i in c);pd.update(rows[i]['domain'] for i in replacement)
   if step+1 in (256,512):
    expected=next(q for q in control['curve'] if q['updates']==step+1);assert full.hexdigest()==expected['schedule_sha256'];points[str(step+1)]=dict(control_schedule_sha256=full.hexdigest(),balanced_schedule_sha256=changed.hexdigest(),shared96_sha256=shared.hexdigest())
  assert sum(before.values())==sum(after.values())==16384 and set(after.values())=={4096}
  fit=control['curve'][-1]['complete_train']['per_work']
  result=dict(seed=seed,complete_cohort_slots=16384,works={work:dict(source_positions=n,split_group=groups[work],domain=domain[work],position_uniform_exposures=before[work],work_uniform_exposures=after[work],position_uniform_exposures_per_position=before[work]/n,work_uniform_exposures_per_position=after[work]/n,cached_source_pitch_accuracy=fit[work]['pitch_correct']/fit[work]['n']) for work,n in sizes.items()},domain_exposures=dict(position_uniform=dict(cd),work_uniform=dict(pd)),schedule_hashes=points)
  results.append(result);print(json.dumps(result),flush=True)
 report=dict(experiment='v137 existing complete-cohort exposure and proposed work balance',reference_path=str(refpath.relative_to(ROOT)),reference_sha256=sha(refpath.read_bytes()),source_hashes=hashes,complete_positions=4533,bwv1013_position_fraction=3782/4533,complete_works=4,source_records_unchanged=True,new_sources=0,optimizer_updates=0,split_groups_checked_disjoint=True,results=results,limits='Only complete32stream would change; other96slots unchanged, all labels/source files retained. Canonical work balance is not collection/genre/independent-composer balance. Domains change because work lengths differ, no domain-neutral claim. Legacy BWV1013reservation note in ACTIVE-MELODY-GOAL predates v119/v121TRAINadmission; it is nowTRAINand cannot be called unseen. No heldout admission/model promotion.',installed=False)
 (ROOT/'training/reports/work-exposure-v137.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
