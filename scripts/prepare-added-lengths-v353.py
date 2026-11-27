"""Keep all72 original examples at full weight; add matched real-history queries."""
import collections,gzip,importlib.util,json,random,sys
from pathlib import Path
import torch
from safetensors.torch import save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('previous',ROOT/'scripts/train-lengths-v351.py');previous=importlib.util.module_from_spec(sp);sp.loader.exec_module(previous)
p=previous.p;e=p.e;t=p.t;R=p.R;A=ROOT/'training/research-archives/added-lengths-v353';C=Path('/workspace/pretrained-model-cache/added-lengths-v353');STEPS=600;sha=p.sha;write=p.write
from training.authentic_lengths_v350 import full_indices,crop,KEYS

def extra_draws(records,tensors,seed):
 rng=random.Random(seed+353000);pools={d:[i for i,r in enumerate(records) if r['metadata']['domain']==d and r['metadata']['split']=='train' and r['metadata']['requested_length']==16 and int(tensors['lengths'][i])==16] for d in ('old','new','solo')};template=list(previous.SPARSE)+[5]*6+[6]*2;assert len(template)==18 and sum(template)==144;out=[]
 for step in range(STEPS):
  ids=[rng.choice(pools[d]) for d in ('old','new','solo') for _ in range(6)];lengths=template[:];rng.shuffle(lengths);out.append(dict(ids=ids,lengths=lengths))
 return out

def main():
 records,vocab,tensors,old_count,*_=e.setup();A.mkdir(exist_ok=True);C.mkdir(exist_ok=True);full=full_indices(records);draws=json.loads((R/'solo-expansion-v340-draws.json').read_text());base=json.loads((R/'feedback-v347-preparation.json').read_text());old=json.loads((R/'authentic-lengths-v350-preparation.json').read_text());results={}
 protocol=dict(date='2026-11-27',implementation_sha256=sha(Path(__file__)),crop_helper_sha256=sha(ROOT/'training/authentic_lengths_v350.py'),draws_sha256=sha(R/'solo-expansion-v340-draws.json'),baseline_sha256=sha(R/'feedback-v347-preparation.json'),curve_baseline_sha256=sha(R/'authentic-lengths-v350-preparation.json'),steps=STEPS,
  design='Original first600expandedv340main72 inputs/targets kept exactly, fullweight1. Add18 genuineTRAIN fullhistory16positions,6perdomainold/new/solo; control suffix8each, broad sparse lengths5,6,7,9..15 plus6extra5and2extra6 shuffled. Both addedqueries18 and actualnote tokens144eachbatch; main untouched. No teacher/self-feedback/fabricatedtarget. Added views use original fullnote true labels; same lastobservednote, so interval label remains correct.',frozen_before_candidate_training=True,installed=False)
 e.c.t.b.t.role.freeze(R/'added-lengths-v353-protocol.json',protocol)
 for seed in (17,29):
  rows=extra_draws(records,tensors,seed);path=A/f'extra-{seed}.json.gz';path.write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0));checked=0
  for step,row in enumerate(rows):
   ids=row['ids'];assert all(records[i]['metadata']['split']=='train' and int(tensors['lengths'][i])==16 for i in ids);a=crop(tensors,ids,[8]*18);b=crop(tensors,ids,row['lengths']);assert int(a['lengths'].sum())==int(b['lengths'].sum())==144
   if step%20==0:
    from training.macro_note_model_v324 import note_arrays
    for j,i in enumerate(ids):
     x,y,z,l=note_arrays(records[i]['input']['notes'][-row['lengths'][j]:]);assert torch.equal(x,b['pitch'][j]) and torch.equal(y,b['interval'][j]) and torch.equal(z,b['numeric'][j]) and l==int(b['lengths'][j]);checked+=1
  model,parent=p.p.initial(seed,vocab);init=C/f'seed{seed}-initial.safetensors';save_file({k:v.contiguous() for k,v in model.state_dict().items()},str(init));assert sha(init)==base['seeds'][str(seed)]['initial_sha256']==old['seeds'][str(seed)]['initial_sha256'];main=[x['expanded'] for x in draws[str(seed)][:600]];tokens=sum(int(tensors['lengths'][row].sum()) for row in main)
  results[str(seed)]=dict(initial_sha256=sha(init),extra_archive=path.name,extra_sha256=sha(path),main_source_target_instances=43200,main_input_note_tokens=tokens,extra_source_target_instances=10800,extra_input_note_tokens=86400,extra_views_reencoded_from_source=checked,extra_requested_counts=collections.Counter(l for r in rows for l in r['lengths']));print('PREPARED',seed,results[str(seed)],flush=True)
 write(R/'added-lengths-v353-preparation.json',dict(complete=True,optimizer_updates=0,protocol_sha256=sha(R/'added-lengths-v353-protocol.json'),seeds=results,installed=False))
if __name__=='__main__':main()
