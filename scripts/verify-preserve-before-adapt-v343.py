"""Independent complete replay from the capability-preserving initial checkpoints."""
import gzip,hashlib,importlib.util,io,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load,load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('trial',ROOT/'scripts/train-preserve-before-adapt-v343.py');s=importlib.util.module_from_spec(sp);sp.loader.exec_module(s)
vp=importlib.util.spec_from_file_location('checks',ROOT/'scripts/verify-solo-expansion-v340.py');checks=importlib.util.module_from_spec(vp);vp.loader.exec_module(checks)
fp=importlib.util.spec_from_file_location('F5',ROOT/'scripts/audit-f5-visible-v341.py');f5=importlib.util.module_from_spec(fp);fp.loader.exec_module(f5)
from training.relative_note_model_v329 import logits
from training.studio_task_learning import flags

def native_check(model,info,cases,vocab,F5=False):
 path=s.A/info['archive'];assert s.t.e.c.t.b.t.role.sha(path)==info['sha256'];data=json.loads(gzip.decompress(path.read_bytes()));summaries={} if F5 else [];pairs=regenerated=0
 for policy,rows in data.items():
  assert len(rows)==((12 if policy=='sample' else 6) if F5 else (110 if policy=='sample' else 55))
  for r in rows:
   p=[n['on']['pitch'] for n in r['pairs']];prefix=[n['pitch'] for n in cases[r['name']]['events'][::2]];assert r['flags']==flags(p) and r['visible']==checks.independent_visible(prefix,p) and len(p)==24
   for pair in r['pairs']:
    a,b=pair['on'],pair['off'];assert a['inst']==b['inst']==1 and a['pitch']==b['pitch'] and 0<=a['pitch']<128 and 0<a['vel']<=127 and b['vel']==0 and a['time']>=0 and b['time']>0;pairs+=1
  if F5:summaries[policy]=dict(n=len(rows),generated_same8=sum(r['flags']['same8'] for r in rows),visible_same8=sum(r['visible']['same8_touching_generated'] for r in rows),visible_same24=sum(r['visible']['same24_touching_generated'] for r in rows),max_visible_same=max(r['visible']['longest_same_run_touching_generated'] for r in rows))
  else:
   for suite in ('primary80','short30'):
    rr=[r for r in rows if r['suite']==suite];summaries.append(dict(policy=policy,suite=suite,n=len(rr),flags={k:sum(r['flags'][k] for r in rr) for k in ('same4','same8','alternating8')},visible={k:sum(r['visible'][k] for r in rr) for k in ('same8_touching_generated','same24_touching_generated','alternating8_touching_generated')},max_visible_same=max(r['visible']['longest_same_run_touching_generated'] for r in rr)))
  torch.set_num_threads(1)
  for idx in ([0,len(rows)-1] if F5 else [0,len(rows)//2,len(rows)-1]):
   r=rows[idx];assert s.t.e.attach(s.t.e.c.t.b.t.generate(model,cases[r['name']],vocab,policy),cases[r['name']])==r;regenerated+=24
 assert summaries==info['summaries'];return pairs,regenerated

def main():
 records,vocab,tensors,old_count,positions,lookup=s.t.e.setup();p=json.loads((s.R/'preserve-before-adapt-v343-protocol.json').read_text())
 for filename,key in [('scripts/train-preserve-before-adapt-v343.py','implementation_sha256'),('scripts/train-retain-vocal-v342.py','training_function_sha256'),('scripts/train-solo-expansion-v340.py','source_implementation_sha256'),('training/canonical_widen_v338.py','widening_sha256')]:assert s.t.e.c.t.b.t.role.sha(ROOT/filename)==p[key]
 dp=s.R/'solo-expansion-v340-draws.json';assert s.t.e.c.t.b.t.role.sha(dp)==p['draws_sha256'];draws=json.loads(dp.read_text());assert s.t.e.c.t.b.t.role.sha(s.t.e.DATA/'train-vocabulary.json')==p['vocabulary_sha256']
 receipt=json.loads((s.R/'solo-expansion-v340-verification.json').read_text());assert receipt['complete'] and all(x['unique_positions']==19783 for x in receipt['source_position_sampler_verified'].values())
 ids=[i for i,r in enumerate(records[:old_count]) if r['metadata']['split']=='train' and r['metadata']['domain']=='old' and r['metadata']['requested_length'] in (4,8,16) and r['metadata']['source_fullhistory_kind']!='repeat_exit'];assert len(ids)==13803
 index=torch.full((len(records),),-1,dtype=torch.long);index[ids]=torch.arange(len(ids));cache={seed:load_file(str(s.t.A/f'teacher{seed}.safetensors')) for seed in (17,29)}
 for seed in cache:
  assert s.t.e.c.t.b.t.role.sha(s.t.A/f'teacher{seed}.safetensors')==p['starting_teachers'][str(seed)]['cache_sha256'] and cache[seed]['ids'].tolist()==ids
  assert all(records[i]['metadata']['split']=='train' for i in ids)
 nativep=json.loads((s.R/'macro-native-v325-protocol.json').read_text());cases={r['name']:r for r in nativep['cases']};f5cases={r['name']:r for r in f5.cases()};data=json.loads((s.R/'preserve-before-adapt-v343-training.json').read_text());reports=[];results=[];baseline_seen={};updates=pairs=regen=0
 for item in data['results']:
  r=json.loads((s.R/item['report']).read_text());reports.append(r);assert r['protocol_sha256']==s.t.e.c.t.b.t.role.sha(s.R/'preserve-before-adapt-v343-protocol.json')
  archive=s.A/r['archive'];assert s.t.e.c.t.b.t.role.sha(archive)==r['archive_sha256']
  with tarfile.open(archive) as tar:ib=tar.extractfile('initial.safetensors').read();wb=tar.extractfile('model.safetensors').read();ob=tar.extractfile('optimizer.pt').read()
  assert hashlib.sha256(ib).hexdigest()==r['initial_sha256']==r['cross_process_initial_sha256'] and hashlib.sha256(wb).hexdigest()==r['weights_sha256'] and hashlib.sha256(ob).hexdigest()==r['optimizer_sha256']
  initial=load(ib);model,teacher,digest=s.initial(r['seed'],vocab);assert digest==p['starting_teachers'][str(r['seed'])]['teacher_archive_sha256'];assert all(torch.equal(v,initial[k]) for k,v in model.state_dict().items())
  if r['seed'] not in baseline_seen:
   pre=s.initial_check(model,teacher,records,tensors,cache[r['seed']]);assert pre['initial_genuine_correct']==r['preflight']['initial_genuine_correct']==(63 if r['seed']==17 else 62)
   assert r['preflight']['max_initial_teacher_logprob_error']<3e-5 and abs(r['preflight']['mean_initial_KL'])<1e-6
   assert s.t.e.source_scores(model,records,tensors,old_count)==r['baseline_source'];n,g=native_check(model,r['baseline_native'],cases,vocab);pairs+=n;regen+=g;n,g=native_check(model,r['baseline_F5'],f5cases,vocab,True);pairs+=n;regen+=g
   baseline_seen[r['seed']]=(r['initial_sha256'],r['baseline_source'],r['baseline_native'],r['baseline_F5'])
  else:assert baseline_seen[r['seed']]==(r['initial_sha256'],r['baseline_source'],r['baseline_native'],r['baseline_F5'])
  model.load_state_dict(initial,strict=True);opt,trace=s.t.train_run(model,tensors,[x['expanded'] for x in draws[str(r['seed'])]],r['seed'],r['weight'],cache[r['seed']],index,expected=r);updates+=1152
  saved=torch.load(io.BytesIO(ob),map_location='cpu',weights_only=True);assert saved['step']==1152 and saved['losses']==r['losses'] and saved['kls']==r['kls'] and saved['anchor_counts']==r['anchor_counts']
  s.t.e.c.t.b.t.role.same_tree(model.state_dict(),load(wb));s.t.e.c.t.b.t.role.same_tree(opt.state_dict(),saved['optimizer']);assert torch.equal(torch.get_rng_state(),saved['rng'])
  assert torch.equal(model.pitch.weight,initial['pitch.weight']) and torch.equal(model.pitch.bias,initial['pitch.bias'])
  assert s.t.e.source_scores(model,records,tensors,old_count)==r['source'];n,g=native_check(model,r['native'],cases,vocab);pairs+=n;regen+=g;n,g=native_check(model,r['F5'],f5cases,vocab,True);pairs+=n;regen+=g
  failures=s.gates(r['source'],r['native'],r['F5'],r['baseline_source'],r['baseline_native'],r['baseline_F5']);assert failures==r['failures'] and (not failures)==r['passes_local_gates']
  results.append(dict(label=r['label'],all_training_replayed_cross_process_exact=True,all_source_and_gates_recomputed=True));print('VERIFIED',r['label'],flush=True)
 comparisons=[]
 for seed in (17,29):
  a=next(r for r in reports if r['seed']==seed and r['arm']=='control');b=next(r for r in reports if r['seed']==seed and r['arm']=='preserve');comparisons.append(dict(seed=seed,preserve_vs_control=s.t.e.compare(b['source'],b['native'],a['source'],a['native'])))
 assert comparisons==data['comparisons'] and updates==4608 and pairs==26352 and regen==1440
 s.t.e.c.t.b.t.role.write(s.R/'preserve-before-adapt-v343-verification.json',dict(complete=True,actual_candidate_updates=4608,independent_cross_process_replay_updates=updates,initial_and_final_native_and_F5_pairs_checked=pairs,
  selected_pairs_regenerated_exact=regen,other_pairs_not_independently_regenerated=True,initial_state_regenerated_cross_process_exact=True,starting_capability_and_nearzero_teacher_KL_verified=True,
  all_initial_final_optimizer_archives_verified=4,teacher_anchors_TRAIN_only=True,all_source_and_gates_recomputed=True,results=results,installed=False,musicality_verified=False))
if __name__=='__main__':main()
