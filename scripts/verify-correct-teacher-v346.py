"""Independently verify mask eligibility, matching, teacher values and full optimization replay."""
import collections,gzip,hashlib,importlib.util,io,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load,load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('trial',ROOT/'scripts/train-correct-teacher-v346.py');n=importlib.util.module_from_spec(sp);sp.loader.exec_module(n)
vp=importlib.util.spec_from_file_location('nativechecks',ROOT/'scripts/verify-preserve-before-adapt-v343.py');v=importlib.util.module_from_spec(vp);vp.loader.exec_module(v)
from training.relative_note_model_v329 import logits

def preparation(records,tensors,draws):
 p=json.loads((n.R/'correct-teacher-v345-preparation.json').read_text());prior=json.loads((n.R/'preserve-before-adapt-v343-protocol.json').read_text());assert p['draws_sha256']==prior['draws_sha256'];assert n.p.sha(n.e.DATA/'train-vocabulary.json')==prior['vocabulary_sha256'];assert n.p.sha(ROOT/'scripts/prepare-correct-teacher-v345.py')==p['implementation_sha256'];assert n.p.sha(n.R/'solo-expansion-v340-draws.json')==p['draws_sha256'];out={}
 for seed in (17,29):
  path=n.t.A/f'teacher{seed}.safetensors';assert n.p.sha(path)==p['teacher_cache_sha256'][str(seed)];cache=load_file(str(path));info=p['seeds'][str(seed)];path=n.p.A/info['archive'];assert n.p.sha(path)==info['sha256'];data=json.loads(gzip.decompress(path.read_bytes()));batches=[x['expanded'] for x in draws[str(seed)]]
  assert data==n.p.build(records,tensors,cache,batches,seed)
  teacher,digest=n.t.teacher_model(seed);teacher.eval();torch.set_num_threads(4);live=[]
  with torch.inference_mode():
   for start in range(0,len(cache['ids']),256):live.append(logits(teacher,tensors,cache['ids'][start:start+256].tolist())[1].log_softmax(-1))
  live=torch.cat(live);assert float((live-cache['logprob']).abs().max())<=2e-5;assert bool(torch.allclose(cache['logprob'].logsumexp(-1),torch.zeros(len(cache['ids'])),atol=2e-6))
  ids=cache['ids'].tolist();idx={i:j for j,i in enumerate(ids)};correct={i for i,j in idx.items() if int(live[j].argmax())==int(tensors['y'][i,0])};assert len(correct)==info['correct_rows']
  for i in ids:
   m=records[i]['metadata'];assert m['domain']=='old' and m['split']=='train' and m['requested_length'] in (4,8,16) and m['source_fullhistory_kind']!='repeat_exit'
  assert len(data['rows'])==len(batches)==1152
  for mask,batch in zip(data['rows'],batches):
   expected=[j for j,i in enumerate(batch) if i in correct];assert expected==mask['correct']
   strata=[]
   for arm in ('correct','matched'):
    selected=mask[arm];assert selected==sorted(set(selected)) and all(0<=j<len(batch) and batch[j] in idx for j in selected)
    strata.append(collections.Counter((records[batch[j]]['metadata']['source_fullhistory_kind'],records[batch[j]]['metadata']['requested_length']) for j in selected))
   assert strata[0]==strata[1]
  out[seed]=(cache,data['rows']);print('MASKS_VERIFIED',seed,info['correct_rows'],flush=True)
 n.p.write(n.R/'correct-teacher-v345-verification.json',dict(complete=True,optimizer_updates=0,all_teacher_queries_recomputed=27606,all_2304_batch_masks_verified=True,selection_TRAIN_only=True,correctness_and_per_batch_cohort_length_count_matching=True,random_masks_exactly_rebuilt=True,installed=False))
 return out

def independent_confusion(model,records,tensors,expected):
 count=0;model.eval();torch.set_num_threads(4)
 for scope,c in expected.items():
  domain,split=scope.split('/');ids=[i for i,r in enumerate(records) if r['metadata']['domain']==domain and r['metadata']['split']==split and r['metadata']['requested_length']==16 and r['metadata']['source_fullhistory_kind'] in ('repeat_continue','repeat_exit')];cc=[0,0,0,0];exact=0
  with torch.inference_mode():
   for start in range(0,len(ids),97):
    batch=ids[start:start+97];pred=logits(model,tensors,batch)[1].argmax(-1).tolist()
    for i,z in zip(batch,pred):
     last=int(tensors['pitch'][i,int(tensors['lengths'][i])-1]);y=int(tensors['y'][i,0]);positive=y==last;same=z==last;cc[0 if positive and same else 1 if positive else 2 if same else 3]+=1;exact+=int(not positive and z==y);count+=1
  assert cc==[c[k] for k in ('TP','FN','FP','TN')] and exact==c['exact_exit_pitch_correct'] and sum(cc)==c['n']
 return count

def main():
 records,vocab,tensors,old_count,*_=n.e.setup();draws=json.loads((n.R/'solo-expansion-v340-draws.json').read_text());prepared=preparation(records,tensors,draws)
 if '--preparation-only' in sys.argv:return
 p=json.loads((n.R/'correct-teacher-v346-protocol.json').read_text());assert p['implementation_sha256']==n.p.sha(ROOT/'scripts/train-correct-teacher-v346.py');assert p['preparation_sha256']==n.p.sha(n.R/'correct-teacher-v345-preparation.json');assert p['previous_training_sha256']==n.p.sha(ROOT/'scripts/train-preserve-before-adapt-v343.py');assert p['confusion_sha256']==n.p.sha(ROOT/'scripts/audit-repeat-decisions-v344.py')
 data=json.loads((n.R/'correct-teacher-v346-training.json').read_text());nativep=json.loads((n.R/'macro-native-v325-protocol.json').read_text());cases={x['name']:x for x in nativep['cases']};f5cases={x['name']:x for x in v.f5.cases()};v.s.A=n.A;updates=pairs=regen=decisions=0;reports=[]
 for item in data['results']:
  r=json.loads((n.R/item['report']).read_text());reports.append(r);assert r['protocol_sha256']==n.p.sha(n.R/'correct-teacher-v346-protocol.json');path=n.A/r['archive'];assert n.p.sha(path)==r['archive_sha256']
  base=json.loads((n.R/f"preserve-before-adapt-v343-control-{r['seed']}.json").read_text())
  for arm in ('control','preserve'):assert p['previous_reports'][str(r['seed'])][arm]==n.p.sha(n.R/f"preserve-before-adapt-v343-{arm}-{r['seed']}.json")
  with tarfile.open(path) as tf:ib=tf.extractfile('initial.safetensors').read();wb=tf.extractfile('model.safetensors').read();ob=tf.extractfile('optimizer.pt').read()
  assert hashlib.sha256(ib).hexdigest()==r['initial_sha256']==base['initial_sha256'];assert hashlib.sha256(wb).hexdigest()==r['weights_sha256'] and hashlib.sha256(ob).hexdigest()==r['optimizer_sha256']
  initial=load(ib);fresh,_,_=n.s.initial(r['seed'],vocab);n.e.c.t.b.t.role.same_tree(fresh.state_dict(),initial);model=n.t.make(vocab,initial);cache,masks=prepared[r['seed']];index=torch.full((len(records),),-1,dtype=torch.long);index[cache['ids']]=torch.arange(len(cache['ids']))
  opt,trace=n.train_run(model,tensors,[x['expanded'] for x in draws[str(r['seed'])]],masks,r['seed'],r['arm'],cache,index,expected=r);updates+=1152;saved=torch.load(io.BytesIO(ob),map_location='cpu',weights_only=True)
  for k in trace:assert saved[k]==r[k]
  assert saved['step']==1152 and torch.equal(torch.get_rng_state(),saved['rng']);n.e.c.t.b.t.role.same_tree(opt.state_dict(),saved['optimizer']);n.e.c.t.b.t.role.same_tree(model.state_dict(),load(wb));assert torch.equal(model.pitch.weight,initial['pitch.weight']) and torch.equal(model.pitch.bias,initial['pitch.bias'])
  assert n.e.source_scores(model,records,tensors,old_count)==r['source'];assert n.cohorts(model,records,tensors)==r['repeat_confusion'];decisions+=independent_confusion(model,records,tensors,r['repeat_confusion']);assert n.gates(r['source'],r['native'],r['F5'],base,r['repeat_confusion'])==r['failures'];assert (not r['failures'])==r['passes_local_gates']
  a,b=v.native_check(model,r['native'],cases,vocab);pairs+=a;regen+=b;a,b=v.native_check(model,r['F5'],f5cases,vocab,True);pairs+=a;regen+=b;print('VERIFIED',r['label'],flush=True)
 comparisons=[]
 for seed in (17,29):
  a=next(r for r in reports if r['seed']==seed and r['arm']=='matched');b=next(r for r in reports if r['seed']==seed and r['arm']=='correct');assert a['anchor_counts']==b['anchor_counts'] and a['selected_counts']==b['selected_counts'];comparisons.append(dict(seed=seed,correct_vs_matched=n.e.compare(b['source'],b['native'],a['source'],a['native'])))
 assert comparisons==data['comparisons'] and updates==4608 and pairs==17568 and regen==960
 n.p.write(n.R/'correct-teacher-v346-verification.json',dict(complete=True,actual_candidate_updates=4608,independent_cross_process_replay_updates=updates,loss_KL_counts_final_weights_optimizer_RNG_exact=True,all_initial_final_optimizer_archives_verified=4,source_and_gates_recomputed=True,independent_scalar_repeat_decisions=decisions,native_F5_pairs_checked=pairs,selected_pairs_regenerated_exact=regen,other_pairs_not_independently_regenerated=True,installed=False,musicality_verified=False))
if __name__=='__main__':main()
