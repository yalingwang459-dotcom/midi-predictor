"""Verify causal progress features, neutral parents, optimization and raw full-history decoding."""
import collections,gzip,hashlib,importlib.util,io,json,math,sys,tarfile
from fractions import Fraction
from pathlib import Path
import torch
from safetensors.torch import load,load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('trial',ROOT/'scripts/train-observed-progress-v358.py');n=importlib.util.module_from_spec(sp);sp.loader.exec_module(n)
vp=importlib.util.spec_from_file_location('oldchecks',ROOT/'scripts/verify-lengths-v351.py');v=importlib.util.module_from_spec(vp);vp.loader.exec_module(v)
from training.observed_progress_v357 import array_progress,history_progress
from training.macro_note_model_v324 import note_arrays

def manual_progress(notes):
 start=len(notes)-1
 while start and notes[start-1]['pitch']==notes[-1]['pitch']:start-=1
 run=notes[start:];elapsed=sum(float(Fraction(x['duration_quarters'])) for x in run)+sum(float(Fraction(x['wait_quarters'])) for x in run[1:]);return [math.log1p(len(run)),math.log1p(elapsed)]

def native_check(model,info,cases,vocab,f5=False):
 path=n.A/info['archive'];assert n.p.sha(path)==info['sha256'];data=json.loads(gzip.decompress(path.read_bytes()));summary={} if f5 else [];pairs=regen=0
 for policy,rows in data.items():
  assert len(rows)==((12 if policy=='sample' else 6) if f5 else (110 if policy=='sample' else 55))
  for row in rows:
   pitches=[p['on']['pitch'] for p in row['pairs']];prefix=[x['pitch'] for x in cases[row['name']]['events'][::2]];assert len(pitches)==24 and row['flags']==v.v.flags(pitches) and row['visible']==v.v.checks.independent_visible(prefix,pitches)
   for z in row['pairs']:
    a,b=z['on'],z['off'];assert a['inst']==b['inst']==1 and a['pitch']==b['pitch'] and 0<=a['pitch']<128 and 0<a['vel']<=127 and b['vel']==0 and a['time']>=0 and b['time']>0;pairs+=1
  if f5:summary[policy]=dict(n=len(rows),generated_same8=sum(r['flags']['same8'] for r in rows),visible_same8=sum(r['visible']['same8_touching_generated'] for r in rows),visible_same24=sum(r['visible']['same24_touching_generated'] for r in rows),max_visible_same=max(r['visible']['longest_same_run_touching_generated'] for r in rows))
  else:
   for suite in ('primary80','short30'):
    rr=[r for r in rows if r['suite']==suite];summary.append(dict(policy=policy,suite=suite,n=len(rr),flags={k:sum(r['flags'][k] for r in rr) for k in ('same4','same8','alternating8')},visible={k:sum(r['visible'][k] for r in rr) for k in ('same8_touching_generated','same24_touching_generated','alternating8_touching_generated')},max_visible_same=max(r['visible']['longest_same_run_touching_generated'] for r in rr)))
  selected=[0,len(rows)-1] if f5 else [0,len(rows)//2,len(rows)-1]
  if not f5 and policy=='greedy':selected.append(next(j for j,r in enumerate(rows) if r['name']=='short2-input9-stream17'))
  torch.set_num_threads(1)
  for j in sorted(set(selected)):
   r=rows[j];assert n.e.attach(n.generate(model,cases[r['name']],vocab,policy),cases[r['name']])==r;regen+=24
 assert summary==info['summaries'];return pairs,regen

def probe_check(model,info,vocab):
 path=n.A/info['archive'];assert n.p.sha(path)==info['sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));cases=n.probe_cases();assert len(rows)==8;maximum=cases24=0;torch.set_num_threads(1)
 for case,row in zip(cases,rows):
  assert n.e.attach(n.generate(model,case,vocab,'greedy',64),case)==row;history=[]
  for on,off in zip(case['events'][::2],case['events'][1::2]):history.append(dict(pitch=on['pitch'],velocity=on['vel'],duration_quarters=str(Fraction(str(off['time']))*Fraction(4,3)),wait_quarters='0' if not history else str(Fraction(str(on['time']))*Fraction(4,3))))
  for pair in row['pairs']:
   assert torch.allclose(history_progress(history),torch.tensor([manual_progress(history)]),atol=2e-6,rtol=0);a,b=pair['on'],pair['off'];assert a['inst']==b['inst']==1 and a['pitch']==b['pitch'] and 0<=a['pitch']<128 and a['vel']>0 and b['vel']==0 and a['time']>=0 and b['time']>0;history.append(dict(pitch=a['pitch'],velocity=a['vel'],duration_quarters=str(Fraction(str(b['time']))*Fraction(4,3)),wait_quarters=str(Fraction(str(a['time']))*Fraction(4,3))))
  ps=[x['on']['pitch'] for x in row['pairs']];m=max(len(list(g)) for _,g in n.itertools.groupby(ps));maximum=max(maximum,m);cases24+=int(m>=24);assert row['flags']==v.v.flags(ps) and row['visible']==v.v.checks.independent_visible([x['pitch'] for x in case['events'][::2]],ps)
 assert info['max_generated_same']==maximum and info['cases24']==cases24;return 512

def main():
 records,vocab,tensors,old_count,*_=n.e.setup();raw=v.raw_curves(records);pre=json.loads((n.R/'observed-progress-v357-preparation.json').read_text());pp=json.loads((n.R/'observed-progress-v357-protocol.json').read_text());protocol=json.loads((n.R/'observed-progress-v358-protocol.json').read_text());assert pre['protocol_sha256']==n.p.sha(n.R/'observed-progress-v357-protocol.json') and protocol['preparation_sha256']==n.p.sha(n.R/'observed-progress-v357-preparation.json');assert pp['implementation_sha256']==n.p.sha(ROOT/'scripts/prepare-observed-progress-v357.py');assert pp['model_sha256']==protocol['model_sha256']==n.p.sha(ROOT/'training/observed_progress_v357.py');assert protocol['implementation_sha256']==n.p.sha(ROOT/'scripts/train-observed-progress-v358.py');assert protocol['source_sampler_sha256']==n.p.sha(ROOT/'scripts/prepare-added-lengths-v353.py');assert protocol['training_function_sha256']==n.p.sha(ROOT/'scripts/train-added-lengths-v354.py')
 expected=torch.tensor([manual_progress(r['input']['notes']) for r in records]);hist=collections.Counter();maxfeatureerror=0.
 for start in range(0,len(records),512):
  ids=list(range(start,min(start+512,len(records))));z=array_progress(tensors['pitch'][ids],tensors['numeric'][ids],tensors['lengths'][ids]);error=float((z-expected[ids]).abs().max());assert error<=2e-6;maxfeatureerror=max(maxfeatureerror,error)
  for i in ids:
   if records[i]['metadata']['split']=='train':hist[round(math.expm1(float(expected[i,0])))]+=1
 assert {str(k):v for k,v in hist.items()}==pre['TRAIN_observed_view_run_count_histogram'] and max(hist)==pre['TRAIN_max_observed_run']==12
 path=n.A/'draws.json.gz';assert n.p.sha(path)==protocol['draws_sha256'];draws=json.loads(gzip.decompress(path.read_bytes()));original=json.loads((n.R/'solo-expansion-v340-draws.json').read_text());prepared={};np=json.loads((n.R/'macro-native-v325-protocol.json').read_text());cases={x['name']:x for x in np['cases']};f5cases={x['name']:x for x in n.f5_cases()};index=json.loads((n.R/'observed-progress-v358-training.json').read_text());reports=[json.loads((n.R/x['report']).read_text()) for x in index['results']];pairs=regen=probepairs=updates=queries=decisions=0;maxcurveerror=0.
 for seed in (17,29):
  mainb=draws['main'][str(seed)];extra=draws['extra'][str(seed)];assert mainb==[x['expanded'] for x in original[str(seed)][600:]]+[x['expanded'] for x in original[str(seed)][:48]] and extra==n.p.prior.p.extra_draws(records,tensors,seed+4000)
  assert all(records[i]['metadata']['split']=='train' for row in mainb for i in row);assert all(records[i]['metadata']['split']=='train' and len(records[i]['input']['notes'])==16 for row in extra for i in row['ids']);base=json.loads((n.R/f'added-lengths-v354-sparse-{seed}.json').read_text());assert pp['parents'][str(seed)]==n.p.sha(n.R/f'added-lengths-v354-sparse-{seed}.json');path=n.p.C/f'seed{seed}-initial.safetensors';assert n.p.sha(path)==pre['seeds'][str(seed)]['initial_sha256'];initial=load_file(str(path));assert int(torch.count_nonzero(initial['progress.weight']))==0
  with tarfile.open(n.p.prior.A/base['archive']) as tf:parent=load(tf.extractfile('model.safetensors').read())
  assert all(torch.equal(x,initial[k]) for k,x in parent.items());model=n.p.make(vocab,initial,True);assert n.e.source_scores(model,records,tensors,old_count)==base['source'];a,b=v.verify_curve(model,raw,base['length_curve'],base['source']);queries+=a;maxcurveerror=max(maxcurveerror,b);r=next(x for x in reports if x['seed']==seed);a,b=native_check(model,r['baseline_native'],cases,vocab);pairs+=a;regen+=b;a,b=native_check(model,r['baseline_F5'],f5cases,vocab,True);pairs+=a;regen+=b;probepairs+=probe_check(model,r['baseline_probes'],vocab)
  for prev,now in [(base['native'],r['baseline_native']),(base['F5'],r['baseline_F5'])]:assert json.loads(gzip.decompress((n.p.prior.A/prev['archive']).read_bytes()))==json.loads(gzip.decompress((n.A/now['archive']).read_bytes()))
  prepared[seed]=(initial,mainb,extra,base);print('FEATURE_AND_NEUTRAL_BASELINE_VERIFIED',seed,flush=True)
 for r in reports:
  assert r['protocol_sha256']==n.p.sha(n.R/'observed-progress-v358-protocol.json');path=n.A/r['archive'];assert n.p.sha(path)==r['archive_sha256']
  with tarfile.open(path) as tf:ib=tf.extractfile('initial.safetensors').read();wb=tf.extractfile('model.safetensors').read();ob=tf.extractfile('optimizer.pt').read()
  assert hashlib.sha256(ib).hexdigest()==r['initial_sha256'] and hashlib.sha256(wb).hexdigest()==r['weights_sha256'] and hashlib.sha256(ob).hexdigest()==r['optimizer_sha256'];initial,mainb,extra,base=prepared[r['seed']];n.e.c.t.b.t.role.same_tree(load(ib),initial);model=n.p.make(vocab,initial,r['arm']=='progress');opt,trace=n.p.prior.train_run(model,tensors,mainb,extra,r['seed'],r['arm'],expected=r);updates+=600;saved=torch.load(io.BytesIO(ob),map_location='cpu',weights_only=True)
  for key in trace:assert saved[key]==r[key]
  assert saved['step']==600 and torch.equal(torch.get_rng_state(),saved['rng']);n.e.c.t.b.t.role.same_tree(opt.state_dict(),saved['optimizer']);n.e.c.t.b.t.role.same_tree(model.state_dict(),load(wb));assert float(model.progress.weight.norm())==r['progress_weight_norm'];assert (r['progress_weight_norm']>0)==(r['arm']=='progress');assert n.e.source_scores(model,records,tensors,old_count)==r['source'];assert n.p.prior.p.previous.oldtrial.cohorts(model,records,tensors)==r['repeat_confusion'];decisions+=v.scalar.independent_confusion(model,records,tensors,r['repeat_confusion']);a,b=v.verify_curve(model,raw,r['length_curve'],r['source']);queries+=a;maxcurveerror=max(maxcurveerror,b)
  assert n.maximum(r['native'])==r['max_generated_same'];assert n.gates(r['source'],r['native'],r['F5'],r['length_curve'],r['probes'],base,r['max_generated_same'])==r['failures'] and (not r['failures'])==r['passes_local_gates'];a,b=native_check(model,r['native'],cases,vocab);pairs+=a;regen+=b;a,b=native_check(model,r['F5'],f5cases,vocab,True);pairs+=a;regen+=b;probepairs+=probe_check(model,r['probes'],vocab);print('VERIFIED',r['label'],flush=True)
 comparisons=[]
 for seed in (17,29):
  a=next(x for x in reports if x['seed']==seed and x['arm']=='zero');b=next(x for x in reports if x['seed']==seed and x['arm']=='progress');assert a['main_tokens']==b['main_tokens'] and a['extra_tokens']==b['extra_tokens'];comparisons.append(dict(seed=seed,progress_vs_zero=n.e.compare(b['source'],b['native'],a['source'],a['native']),sparse_curve_progress_vs_zero=n.p.prior.p.previous.curve_comparison(b['length_curve'],a['length_curve'],0.),per_step_rng_end_states_equal=a['rng_sha256']==b['rng_sha256']))
 assert comparisons==index['comparisons'] and updates==2400 and pairs==26352 and regen==1584 and probepairs==3072 and queries==169632
 n.p.write(n.R/'observed-progress-v358-verification.json',dict(complete=True,actual_candidate_updates=2400,independent_cross_process_replay_updates=updates,losses_tokens_rng_final_weights_optimizer_exact=True,all_initial_final_optimizer_archives_verified=4,all185190_source_progress_features_independently_rebuilt=True,max_feature_delta=maxfeatureerror,TRAIN_max_run12_verified=True,neutral_initial_and_native_bit_exact=True,independent_raw_curve_queries=queries,max_curve_NLL_delta=maxcurveerror,independent_scalar_repeat_decisions=decisions,native_F5_pairs_checked=pairs,selected_native_pairs_regenerated_exact=regen,other_native_pairs_not_independently_regenerated=True,all64probe_pairs_regenerated_exact=probepairs,uncapped_native_progress_verified_against_raw_history=True,curve_comparison_uses_zero_gain_threshold_not2pp=True,installed=False,musicality_verified=False))
if __name__=='__main__':main()
