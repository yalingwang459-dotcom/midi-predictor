"""Freeze TRAIN-only correctness masks and count/cohort-matched random controls."""
import collections,gzip,importlib.util,json,random,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('previous',ROOT/'scripts/train-preserve-before-adapt-v343.py');s=importlib.util.module_from_spec(sp);sp.loader.exec_module(s)
R=s.R;A=ROOT/'training/research-archives/correct-teacher-v345';write=s.t.e.c.t.b.t.role.write;sha=s.t.e.c.t.b.t.role.sha

def build(records,tensors,cache,batches,seed):
 ids=cache['ids'].tolist();pred=cache['logprob'].argmax(-1);y=tensors['y'][ids,0];correct=(pred==y).tolist();mapping={i:k for k,i in enumerate(ids)};rng=random.Random(seed+345000);rows=[];stats=collections.Counter();profiles={}
 for k,i in enumerate(ids):
  m=records[i]['metadata'];assert m['split']=='train' and m['domain']=='old' and m['requested_length'] in (4,8,16) and m['source_fullhistory_kind']!='repeat_exit'
  key=m['source_fullhistory_kind'];last=int(tensors['pitch'][i,int(tensors['lengths'][i])-1]);d=profiles.setdefault(key,collections.Counter());d['n']+=1;d['teacher_correct']+=int(correct[k]);d['teacher_wrongly_repeats']+=int(int(y[k])!=last and int(pred[k])==last)
 for batch in batches:
  valid=[j for j,i in enumerate(batch) if i in mapping];chosen=[j for j in valid if correct[mapping[batch[j]]]];groups=collections.defaultdict(list)
  for j in valid:
   m=records[batch[j]]['metadata'];groups[m['source_fullhistory_kind'],m['requested_length']].append(j)
  matched=[]
  for key,js in sorted(groups.items()):matched.extend(rng.sample(js,sum(j in chosen for j in js)))
  matched.sort();assert len(matched)==len(chosen)
  rows.append(dict(correct=chosen,matched=matched));stats['original_eligible_instances']+=len(valid);stats['selected_instances_each_arm']+=len(chosen);stats['zero_selected_batches']+=int(not chosen)
  for arm,selected in [('correct',chosen),('matched',matched)]:
   stats[arm+'_teacher_correct_selected']+=sum(correct[mapping[batch[j]]] for j in selected)
 return dict(rows=rows,eligible_rows=len(ids),correct_rows=sum(correct),profiles=profiles,exposure=stats)

def main():
 records,vocab,tensors,old_count,*_=s.t.e.setup();A.mkdir(exist_ok=True);draws=json.loads((R/'solo-expansion-v340-draws.json').read_text());result={}
 for seed in (17,29):
  cache=load_file(str(s.t.A/f'teacher{seed}.safetensors'));out=build(records,tensors,cache,[x['expanded'] for x in draws[str(seed)]],seed);path=A/f'masks-{seed}.json.gz';path.write_bytes(gzip.compress(json.dumps(out,separators=(',',':')).encode(),mtime=0));result[str(seed)]=dict(archive=path.name,sha256=sha(path),eligible_rows=out['eligible_rows'],correct_rows=out['correct_rows'],profiles=out['profiles'],exposure=out['exposure']);print(seed,result[str(seed)],flush=True)
 write(R/'correct-teacher-v345-preparation.json',dict(complete=True,optimizer_updates=0,masks_frozen_before_candidate_training=True,implementation_sha256=sha(Path(__file__)),draws_sha256=sha(R/'solo-expansion-v340-draws.json'),teacher_cache_sha256={str(seed):sha(s.t.A/f'teacher{seed}.safetensors') for seed in (17,29)},seeds=result,scope='TRAIN label-aware loss masks only; exact next-pitch correctness does not certify teacher soft probabilities or musicality. Matched random mask preserves eligible selected occurrence counts separately by source cohort and requested length per batch, including duplicates. Same denominator is original eligible count, no surviving-anchor upweighting. No input/inference modification.',installed=False))
if __name__=='__main__':main()
