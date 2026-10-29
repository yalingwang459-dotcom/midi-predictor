#!/usr/bin/env python3
"""Audit collection integrity and transposed 32-attack overlap before training."""
import hashlib,json,sys
from pathlib import Path
from collections import defaultdict,Counter
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from training.train import load_data
from training.interval_note_model import unpack
ROOT=Path(__file__).resolve().parent.parent

def window_keys(notes,length=32):
 """Rhythm-preserving transposition-invariant exact windows, not aesthetic rules."""
 result=set()
 for i in range(len(notes)-length+1):
  block=notes[i:i+length];p=block[0][2];t=block[0][0]
  signature=tuple((n[2]-p,n[0]-t,n[3]) for n in block)
  result.add(hashlib.sha256(repr(signature).encode()).hexdigest())
 return result

def main():
 folder=ROOT/'training/data/repertoire-collection-personal-v45';manifest,rows,dh=load_data(folder);old,oldrows,oldhash=load_data(ROOT/'training/data/source-integrity-personal-v29');assert oldhash==manifest['parent_data_hash']
 index=defaultdict(set);oldgroups={w['composition_id'] for w in old['works']};newgroups={w['composition_id'] for w in manifest['works']};assert not oldgroups&newgroups
 seen=Counter();bad=0
 for split,rr in oldrows.items():
  for r in rr:
   notes,target=unpack(r)
   for key in window_keys(notes+[target]):index[key].add(('old:'+split,r['composition_id']))
 for split,rr in rows.items():
  for r in rr:
   notes,target=unpack(r);events=notes+[target]
   bad+=sum(b[0]<a[0]+a[3] for a,b in zip(events,events[1:]));seen[(split,r['style'])]+=1
 assert bad==0
 for line in (folder/'source-melodies.jsonl').open():
  source=json.loads(line);notes=[(round(n['start_beat']*24),0,n['pitch'],round(n['duration_beats']*24),n['velocity']) for n in source['notes']]
  for key in window_keys(notes):index[key].add(('new:'+source['split'],source['composition_id']))
 collisions=[]
 for key,owners in index.items():
  if len({p for p,g in owners})>1 and any(p.startswith('new:') for p,g in owners):collisions.append(dict(window_hash=key,owners=sorted(owners)))
 quarantined=sorted({g for c in collisions for p,g in c['owners'] if p.startswith('new:')})
 report=dict(data_hash=dh,work_counts={s:dict(Counter(w['style'] for w in manifest['works'] if w['split']==s)) for s in rows},sample_counts=manifest['sample_counts'],source_notes=sum(w['source_notes'] for w in manifest['works']),distinct_new_work_groups=len(newgroups),quantized_overlap_violations=bad,overlapping_old_work_ids=sorted(oldgroups&newgroups),cross_partition_32attack_windows=len(collisions),quarantined_new_work_groups=quarantined,collisions=collisions,cleared_new_works=len(newgroups)-len(quarantined),optimizer_updates=0,ready_for_training=False,scope='Source inventory only. 32attack exact transposed rhythm windows flag shared material, including legitimate motifs; quarantined groups must be excluded/reviewed before fresh holdout claims. Old overlap coverage is limited to stored64note contexts. Not exhaustive near-duplicate detection or musical quality validation.')
 (ROOT/'training/reports/repertoire-collection-v45-audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ('collisions','quarantined_new_work_groups')},indent=2))
if __name__=='__main__':main()
