"""Independent source-context checks and exact replay of repeat coverage intervention."""
import gzip,hashlib,io,json,sys,tarfile,importlib.util
from pathlib import Path
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def module(name,file):
 sp=importlib.util.spec_from_file_location(name,ROOT/file);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
n=module('trial375','scripts/train-direct-anchor-v375.py');v=module('checks362','scripts/verify-real-future-v362.py');old=module('checks367','scripts/verify-trajectory-preference-v367.py')
from training.forecast_fusion_v363 import make

def independent_fit(model,f,views,good,expected):
 model.eval();pred=[];loss=[]
 with torch.inference_mode():
  for start in range(0,len(views),97):
   q={k:x[start:start+97] for k,x in f.items()};h=model.encode(**{k:q[k] for k in ('pitch','interval','numeric','lengths','progress')});last=q['pitch'][torch.arange(len(h)),q['lengths']-1];z=model.pitch_logits(h,last);pred.extend(z.argmax(-1).tolist());loss.extend((torch.logsumexp(z,1)-z.gather(1,q['target'][:,None])[:,0]).tolist())
 for key,result in expected.items():
  length,kind,subset=key.split('/');length=int(length[1:]);ids=[j for j,v in enumerate(views) if v['length']==length and v['kind']==kind and (subset=='all' or j in good)];assert len(ids)==result['n'];assert sum(pred[j]==int(f['target'][j]) for j in ids)==result['exact_pitch'];assert sum(pred[j]==int(f['pitch'][j,f['lengths'][j]-1]) for j in ids)==result['predicts_same'];assert abs(sum(loss[j] for j in ids)/len(ids)-result['pitch_nll'])<2e-6

def main():
 records,vocab,tensors,old_count,*_=n.p.e.setup();protocol=json.loads((n.R/'direct-anchor-v375-protocol.json').read_text());assert protocol['implementation_sha256']==n.sha(ROOT/'scripts/train-direct-anchor-v375.py') and protocol['prior_implementation_sha256']==n.sha(ROOT/'scripts/train-trajectory-preference-v367.py');assert protocol['coverage_verification_sha256']==n.sha(n.R/'repeat-trajectories-v371-verification.json');assert protocol['helper_sha256']==n.sha(ROOT/'training/direct_anchor_v374.py') and protocol['identifiability_sha256']==n.sha(n.R/'anchor-identifiability-v374.json');assert json.loads((n.R/'anchor-identifiability-v374-verification.json').read_text())['complete'];path=ROOT/'training/research-archives/shared-pairs-v366/pairs.json.gz';assert n.sha(path)==protocol['pair_sha256'];pairs=json.loads(gzip.decompress(path.read_bytes()));features=[n.paths(x) for x in pairs];path=ROOT/'training/research-archives/repeat-trajectories-v371/rows.json.gz';assert n.sha(path)==protocol['coverage_data_sha256'];corpus=json.loads(gzip.decompress(path.read_bytes()));views,coverage=n.coverage_views(corpus);path=n.A/'views.json.gz';assert n.sha(path)==protocol['views_sha256'] and views==json.loads(gzip.decompress(path.read_bytes()));byid={x['source_position']:x for x in corpus}
 summary,unambiguous=n.oracle(views,coverage)
 for j,view in enumerate(views):
  r=byid[view['source_position']];history=r['input'][-view['length']:];assert coverage['lengths'][j]==len(history);assert coverage['pitch'][j,:len(history)].tolist()==[x['pitch'] for x in history];assert int(coverage['target'][j])==r['positive'][0]['pitch']
  for k,x in enumerate(history):
   expected=torch.tensor([__import__('math').log1p(float(__import__('fractions').Fraction(x['duration_quarters']))),0 if k==0 else __import__('math').log1p(float(__import__('fractions').Fraction(x['wait_quarters']))),x['velocity']/127]);assert torch.equal(coverage['numeric'][j,k],expected);assert int(coverage['interval'][j,k])==(255 if k==0 else x['pitch']-history[k-1]['pitch']+127)
  assert torch.equal(coverage['progress'][j],n.b.history_progress(history)[0])
 prep=json.loads((n.R/'real-future-v361-preparation.json').read_text());path=n.p.p.chain.A/prep['rows_archive'];assert n.sha(path)==prep['rows_sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));path=n.A/'draws.json.gz';assert n.sha(path)==protocol['draws_sha256'];draws=json.loads(gzip.decompress(path.read_bytes()));original=json.loads((n.R/'solo-expansion-v340-draws.json').read_text());raw=v.v.v.raw_curves(records);np=json.loads((n.R/'macro-native-v325-protocol.json').read_text());cases={x['name']:x for x in np['cases']};f5cases={x['name']:x for x in n.p.p.n.f5_cases()};v.n.A=n.A;v.v.n.A=n.A;index=json.loads((n.R/'direct-anchor-v375-training.json').read_text());prepared={};parent_fits={};reports=[];prefix_collisions={};source_hashes={};
 for j,view in enumerate(views):
  key=hashlib.sha256(b''.join(coverage[k][j].numpy().tobytes() for k in ('pitch','interval','numeric','lengths','progress'))).hexdigest();source_hashes.setdefault(key,[]).append(view)
 for name in np['greedy_unique_case_names']:
  case=cases[name];history=[]
  for a,b in zip(case['events'][::2],case['events'][1::2]):history.append(dict(pitch=a['pitch'],velocity=a['vel'],duration_quarters=str(__import__('fractions').Fraction(str(b['time']))*__import__('fractions').Fraction(4,3)),wait_quarters='0' if not history else str(__import__('fractions').Fraction(str(a['time']))*__import__('fractions').Fraction(4,3))))
  p1,i1,num,length=n.b.note_arrays(history);cf=dict(pitch=p1,interval=i1,numeric=num,lengths=torch.tensor(length),progress=n.b.history_progress(history)[0]);key=hashlib.sha256(b''.join(cf[k].numpy().tobytes() for k in ('pitch','interval','numeric','lengths','progress'))).hexdigest()
  if key in source_hashes:prefix_collisions[name]=source_hashes[key]
 updates=curvequeries=decisions=checked=regen=extchecked=extregen=0;maxerror=0.;exposures={}
 for seed in (17,29):
  d=draws[str(seed)];assert all(len(d[k])==400 for k in ('main','extra','queries','pairs','coverage'));assert d['main']==[x['expanded'] for x in (original[str(seed)][1096:]+original[str(seed)][:344])];assert d['extra']==n.p.p.n.p.prior.p.extra_draws(records,tensors,seed+28000)[:400];assert d['queries']==n.p.p.future_draws(rows,seed+20000)[:400];assert d['pairs']==n.b.pair_draws(pairs,seed+12000);assert all(records[i]['metadata']['split']=='train' for batch in d['main'] for i in batch) and all(records[i]['metadata']['split']=='train' for batch in d['extra'] for i in batch['ids'])
  for q in d['queries']:assert len({rows[j]['group'] for j in q['rows']})==5 and all(records[old_count+rows[j]['source_position']*6+5]['metadata']['split']=='train' for j in q['rows'])
  assert d['coverage']==n.complete_draws(len(views),seed);flat=[j for batch in d['coverage'] for j in batch];counts=__import__('collections').Counter(flat);assert len(counts)==len(views)==1458 and min(counts.values())==8 and max(counts.values())==9;exposures[str(seed)]=dict(total=len(flat),unique_views=len(counts),unique_source_positions=len({views[j]['source_position'] for j in flat}),min_view_exposures=min(counts.values()),max_view_exposures=max(counts.values()),kinds=dict(__import__('collections').Counter(views[j]['kind'] for j in flat)),lengths=dict(__import__('collections').Counter(views[j]['length'] for j in flat)))
  pr=json.loads((n.R/f'trajectory-preference-v367-preference-{seed}.json').read_text());assert protocol['parents'][str(seed)]==n.sha(n.R/f'trajectory-preference-v367-preference-{seed}.json');path=n.b.A/pr['archive'];assert n.sha(path)==pr['archive_sha256']
  with tarfile.open(path) as tf:state=load(tf.extractfile('model.safetensors').read())
  parent=make(vocab,state,seed,'forecast');parent.eval();torch.set_num_threads(4)
  with torch.inference_mode():reference=[n.scores(parent,f).clone() for f in features]
  assert [x.tolist() for x in reference]==json.loads((n.A/f'reference-{seed}.json').read_text());prepared[seed]=(state,reference,pr)
  parent_fits[str(seed)]=n.fit(parent,coverage,views,unambiguous)
  with torch.inference_mode():
   f={k:x[:32] for k,x in coverage.items()};h=parent.encode(**{k:f[k] for k in ('pitch','interval','numeric','lengths','progress')});last=f['pitch'][torch.arange(32),f['lengths']-1];z=parent.pitch_logits(h,last);scalar=sum(float(torch.logsumexp(z[j],0)-z[j,f['target'][j]]) for j in range(32))/32;assert abs(scalar-float(n.coverage_loss(parent,f)))<1e-6
  print('CAUSAL_SOURCE_COVERAGE_VERIFIED',seed,flush=True)
 for item in index['results']:
  r=json.loads((n.R/item['report']).read_text());reports.append(r);assert r['protocol_sha256']==n.sha(n.R/'direct-anchor-v375-protocol.json') and r['reference_sha256']==n.sha(n.A/f"reference-{r['seed']}.json");path=n.A/r['archive'];assert n.sha(path)==r['archive_sha256']
  with tarfile.open(path) as tf:ib=tf.extractfile('initial.safetensors').read();wb=tf.extractfile('model.safetensors').read();ob=tf.extractfile('optimizer.pt').read()
  assert hashlib.sha256(ib).hexdigest()==r['initial_sha256'] and hashlib.sha256(wb).hexdigest()==r['weights_sha256'] and hashlib.sha256(ob).hexdigest()==r['optimizer_sha256'];state,reference,pr=prepared[r['seed']];n.p.e.c.t.b.t.role.same_tree(state,load(ib));m=make(vocab,state,r['seed'],'forecast');opt,trace=n.train_run(m,tensors,old_count,draws[str(r['seed'])],rows,features,reference,r['seed'],r['arm'],coverage,expected=r);updates+=400;saved=torch.load(io.BytesIO(ob),map_location='cpu',weights_only=True)
  for k in trace:assert saved[k]==r[k]
  assert all(abs(z-(b+.25*(x+c+f)+.1*pos+.5*pref+(1.0 if r['arm']=='anchor' else 0.)*cov))<4e-6 for z,b,x,c,f,pos,pref,cov in zip(r['losses'],r['base_losses'],r['extra_losses'],r['current_losses'],r['future_losses'],r['positive_losses'],r['preference_losses'],r['coverage_losses']));assert saved['step']==400 and torch.equal(torch.get_rng_state(),saved['rng']);n.p.e.c.t.b.t.role.same_tree(m.state_dict(),load(wb));n.p.e.c.t.b.t.role.same_tree(opt.state_dict(),saved['optimizer']);assert all(int(x['step'])==400 for x in saved['optimizer']['state'].values());assert torch.equal(m.generic_weight,state['generic_weight']);assert n.p.e.source_scores(m,records,tensors,old_count)==r['source'];assert n.p.p.n.p.prior.p.previous.oldtrial.cohorts(m,records,tensors)==r['repeat_confusion'];decisions+=v.v.v.scalar.independent_confusion(m,records,tensors,r['repeat_confusion']);a,b=v.v.v.verify_curve(m,raw,r['length_curve'],r['source']);curvequeries+=a;maxerror=max(maxerror,b);n.p.A=n.A;assert n.p.maximum(r['native'])==r['max_generated_same'];fail=n.p.p.n.gates(r['source'],r['native'],r['F5'],r['length_curve'],dict(cases24=r['exact64']['cases24']),pr,r['max_generated_same'])
  torch.set_num_threads(4);assert n.fit(m,coverage,views,unambiguous)==r['anchor_fit'];independent_fit(m,coverage,views,unambiguous,r['anchor_fit'])
  if r['anchor_fit']['L16/repeat_exit/unambiguous']['exact_pitch']/r['anchor_fit']['L16/repeat_exit/unambiguous']['n']<.7:fail.append('anchor_TRAIN/unambiguous_exit70')
  if r['anchor_fit']['L16/repeat_continue/unambiguous']['exact_pitch']/r['anchor_fit']['L16/repeat_continue/unambiguous']['n']<.9:fail.append('anchor_TRAIN/unambiguous_continue90')
  if r['exact64']['AB8']>pr['exact64']['AB8']:fail.append('exact64/AB8_regression')
  assert fail==r['failures'] and (not fail)==r['passes_local_gates'];a,b=v.v.native_check(m,r['native'],cases,vocab);checked+=a;regen+=b;a,b=v.v.native_check(m,r['F5'],f5cases,vocab,True);checked+=a;regen+=b;a,b=v.extended_check(m,r['exact64'],r['native'],vocab,cases);extchecked+=a;extregen+=b;print('VERIFIED',r['label'],flush=True)
 comparisons=[]
 for seed in (17,29):
  a=next(x for x in reports if x['seed']==seed and x['arm']=='anchor');b=next(x for x in reports if x['seed']==seed and x['arm']=='control');comparisons.append(dict(seed=seed,anchor_vs_control=n.p.e.compare(a['source'],a['native'],b['source'],b['native']),identical_token_traces=a['input_tokens']==b['input_tokens'],identical_rng_traces=a['rng_sha256']==b['rng_sha256']))
 assert index['comparisons']==comparisons and updates==1600 and checked==17568 and extchecked==14080 and all(x['identical_token_traces'] and x['identical_rng_traces'] for x in comparisons)
 n.write(n.R/'direct-anchor-v375-verification.json',dict(complete=True,actual_candidate_updates=1600,independent_cross_process_replay_updates=updates,all_losses_tokens_rng_final_weights_optimizer_exact=True,all_initial_final_optimizer_archives_verified=4,all_anchor_causal_contexts_independently_checked=len(views),all_final_anchor_fit_queries_independently_checked=4*len(views),initial_parent_anchor_fits=parent_fits,all_coverage_targets_are_actual_real_source_notes=True,coverage_exposures=exposures,ordinary_initial_prefix_exact_feature_collisions_with_coverage=prefix_collisions,all_draws_TRAIN_only_and_exactly_rebuilt=True,optimizer_state_persists_all400_steps=True,independent_raw_curve_queries=curvequeries,max_curve_NLL_delta=maxerror,independent_scalar_repeat_decisions=decisions,native_F5_pairs_checked=checked,selected_native_pairs_regenerated_exact=regen,exact64_pairs_checked=extchecked,selected_exact64_pairs_regenerated_exact=extregen,other_final_pairs_not_independently_regenerated=True,installed=False,musicality_verified=False))
if __name__=='__main__':main()
