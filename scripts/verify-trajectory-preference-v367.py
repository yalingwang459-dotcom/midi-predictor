"""Separate-process complete replay, causal path math and native regression verification."""
import gzip,hashlib,importlib.util,io,json,sys,tarfile
from pathlib import Path
from fractions import Fraction
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def module(name,path):
 sp=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
n=module('trial367','scripts/train-trajectory-preference-v367.py');v=module('verification362','scripts/verify-real-future-v362.py')
from training.forecast_fusion_v363 import make
from training.observed_progress_v357 import history_progress

def independent_paths(pair,features):
 for sideindex,side in enumerate(('positive','negative')):
  history=list(pair['prefix'])
  for i,target in enumerate(pair[side]):
   j=sideindex*24+i;visible=history[-16:];assert int(features['lengths'][j])==len(visible);assert features['pitch'][j,:len(visible)].tolist()==[x['pitch'] for x in visible];assert int(features['target'][j])==target['pitch']
   for k,x in enumerate(visible):
    expected=torch.tensor([__import__('math').log1p(float(Fraction(x['duration_quarters']))),0 if k==0 else __import__('math').log1p(float(Fraction(x['wait_quarters']))),x['velocity']/127]);assert torch.equal(features['numeric'][j,k],expected);assert int(features['interval'][j,k])==(255 if k==0 else x['pitch']-visible[k-1]['pitch']+127)
   assert torch.equal(features['progress'][j],history_progress(history)[0]);history.append(target)


def main():
 torch.set_num_threads(4);protocol=json.loads((n.R/'trajectory-preference-v367-protocol.json').read_text());assert protocol['implementation_sha256']==n.sha(ROOT/'scripts/train-trajectory-preference-v367.py');assert protocol['pair_verification_sha256']==n.sha(n.R/'shared-pairs-v366-verification.json');records,vocab,tensors,old_count,*_=n.p.e.setup();pairpath=ROOT/'training/research-archives/shared-pairs-v366/pairs.json.gz';assert n.sha(pairpath)==protocol['pair_sha256'];pairs=json.loads(gzip.decompress(pairpath.read_bytes()));features=[n.paths(x) for x in pairs]
 for pair,f in zip(pairs,features):independent_paths(pair,f)
 prep=json.loads((n.R/'real-future-v361-preparation.json').read_text());path=n.p.p.chain.A/prep['rows_archive'];assert n.sha(path)==prep['rows_sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));dp=n.A/'draws.json.gz';assert n.sha(dp)==protocol['draws_sha256'];draws=json.loads(gzip.decompress(dp.read_bytes()));original=json.loads((n.R/'solo-expansion-v340-draws.json').read_text());raw=v.v.v.raw_curves(records);np=json.loads((n.R/'macro-native-v325-protocol.json').read_text());cases={x['name']:x for x in np['cases']};fcases={x['name']:x for x in n.p.p.n.f5_cases()};v.n.A=n.A;v.v.n.A=n.A;index=json.loads((n.R/'trajectory-preference-v367-training.json').read_text());reports=[];updates=curvequeries=decisions=checked=regen=extchecked=extregen=0;maxerror=0.;prepared={}
 for seed in (17,29):
  d=draws[str(seed)];assert len(d['main'])==len(d['extra'])==len(d['queries'])==len(d['pairs'])==400;assert d['main']==[x['expanded'] for x in original[str(seed)][1048:]+original[str(seed)][:296]];assert d['extra']==n.p.p.n.p.prior.p.extra_draws(records,tensors,seed+16000)[:400];assert d['queries']==n.p.p.future_draws(rows,seed+8000)[:400];assert d['pairs']==n.pair_draws(pairs,seed);assert all(records[i]['metadata']['split']=='train' for batch in d['main'] for i in batch);assert all(records[i]['metadata']['split']=='train' for batch in d['extra'] for i in batch['ids'])
  for q in d['queries']:
   assert len({rows[j]['group'] for j in q['rows']})==5;assert all(records[old_count+rows[j]['source_position']*6+5]['metadata']['split']=='train' for j in q['rows'])
  parent=json.loads((n.R/f'forecast-fusion-v363-forecast-{seed}.json').read_text());assert protocol['parents'][str(seed)]==n.sha(n.R/f'forecast-fusion-v363-forecast-{seed}.json');path=ROOT/'training/research-archives/forecast-fusion-v363'/parent['archive'];assert n.sha(path)==parent['archive_sha256']
  with tarfile.open(path) as tf:state=load(tf.extractfile('model.safetensors').read())
  m=make(vocab,state,seed,'forecast');m.eval();torch.set_num_threads(4 if seed==17 else 1)
  with torch.inference_mode():reference=[n.scores(m,f).clone() for f in features]
  assert [x.tolist() for x in reference]==json.loads((n.A/f'reference-{seed}.json').read_text());torch.set_num_threads(4);assert n.p.e.source_scores(m,records,tensors,old_count)==parent['source'];prepared[seed]=(state,reference,parent)
  # Independent scalar chain likelihood equals vector path score (float tolerance only for batching).
  torch.set_num_threads(4 if seed==17 else 1);f=features[0];vals=[]
  with torch.inference_mode():
   for j in range(48):
    h=m.encode(**{k:f[k][j:j+1] for k in ('pitch','interval','numeric','lengths','progress')});last=f['pitch'][j:j+1,f['lengths'][j]-1];z=m.pitch_logits(h,last)[0];vals.append(float(z[f['target'][j]]-torch.logsumexp(z,0)))
  assert max(abs(sum(vals[:24])-float(reference[0][0])),abs(sum(vals[24:])-float(reference[0][1])))<.0005
  # Ranking branch has an actual nonzero parameter gradient at its reference parent.
  margin=((n.scores(m,f)[0]-n.scores(m,f)[1])-(reference[0][0]-reference[0][1]))/24;loss=torch.nn.functional.softplus(-margin);m.zero_grad(set_to_none=True);loss.backward();assert sum(float(x.grad.abs().sum()) for x in m.parameters() if x.grad is not None)>0;assert abs(float(margin.detach()))<1e-6;print('CAUSAL_PATH_AND_REFERENCE_VERIFIED',seed,flush=True)
 for item in index['results']:
  r=json.loads((n.R/item['report']).read_text());reports.append(r);assert r['protocol_sha256']==n.sha(n.R/'trajectory-preference-v367-protocol.json');assert r['reference_sha256']==n.sha(n.A/f"reference-{r['seed']}.json");path=n.A/r['archive'];assert n.sha(path)==r['archive_sha256']
  with tarfile.open(path) as tf:ib=tf.extractfile('initial.safetensors').read();wb=tf.extractfile('model.safetensors').read();ob=tf.extractfile('optimizer.pt').read()
  assert hashlib.sha256(ib).hexdigest()==r['initial_sha256'] and hashlib.sha256(wb).hexdigest()==r['weights_sha256'] and hashlib.sha256(ob).hexdigest()==r['optimizer_sha256'];state,reference,parent=prepared[r['seed']];n.p.e.c.t.b.t.role.same_tree(state,load(ib));m=make(vocab,state,r['seed'],'forecast');opt,trace=n.train_run(m,tensors,old_count,draws[str(r['seed'])],rows,features,reference,r['seed'],r['arm'],expected=r);updates+=400;saved=torch.load(io.BytesIO(ob),map_location='cpu',weights_only=True)
  for k in trace:assert saved[k]==r[k]
  assert all(abs(z-(b+.25*(x+c+f)+.1*pos+(0.5 if r['arm']=='preference' else 0.)*pref))<4e-6 for z,b,x,c,f,pos,pref in zip(r['losses'],r['base_losses'],r['extra_losses'],r['current_losses'],r['future_losses'],r['positive_losses'],r['preference_losses']));assert saved['step']==400 and torch.equal(torch.get_rng_state(),saved['rng']);n.p.e.c.t.b.t.role.same_tree(m.state_dict(),load(wb));n.p.e.c.t.b.t.role.same_tree(opt.state_dict(),saved['optimizer']);assert torch.equal(m.generic_weight,state['generic_weight']);assert n.p.e.source_scores(m,records,tensors,old_count)==r['source'];assert n.p.p.n.p.prior.p.previous.oldtrial.cohorts(m,records,tensors)==r['repeat_confusion'];decisions+=v.v.v.scalar.independent_confusion(m,records,tensors,r['repeat_confusion']);a,b=v.v.v.verify_curve(m,raw,r['length_curve'],r['source']);curvequeries+=a;maxerror=max(maxerror,b);n.p.A=n.A;assert n.p.maximum(r['native'])==r['max_generated_same'];fail=n.p.p.n.gates(r['source'],r['native'],r['F5'],r['length_curve'],dict(cases24=r['exact64']['cases24']),parent,r['max_generated_same'])
  if r['exact64']['AB8']>parent['exact64']['AB8']:fail.append('exact64/AB8_regression')
  assert fail==r['failures'] and (not fail)==r['passes_local_gates'];a,b=v.v.native_check(m,r['native'],cases,vocab);checked+=a;regen+=b;a,b=v.v.native_check(m,r['F5'],fcases,vocab,True);checked+=a;regen+=b;a,b=v.extended_check(m,r['exact64'],r['native'],vocab,cases);extchecked+=a;extregen+=b;m.eval()
  with torch.inference_mode():final=[n.scores(m,f) for f in features]
  margins=[float(((s[0]-s[1])-(ref[0]-ref[1]))/24) for s,ref in zip(final,reference)];assert sum(margins)/len(margins)==r['mean_TRAIN_relative_margin'];assert sum(float(-s[0]/24) for s in final)/len(final)==r['positive_TRAIN_pitch_nll'];print('VERIFIED',r['label'],flush=True)
 comparisons=[]
 for seed in (17,29):
  a=next(x for x in reports if x['seed']==seed and x['arm']=='preference');b=next(x for x in reports if x['seed']==seed and x['arm']=='imitation');comparisons.append(dict(seed=seed,preference_vs_imitation=n.p.e.compare(a['source'],a['native'],b['source'],b['native']),identical_token_traces=a['input_tokens']==b['input_tokens'],identical_rng_traces=a['rng_sha256']==b['rng_sha256']))
 assert index['comparisons']==comparisons and updates==1600 and checked==17568 and extchecked==14080 and all(x['identical_token_traces'] and x['identical_rng_traces'] for x in comparisons)
 n.write(n.R/'trajectory-preference-v367-verification.json',dict(complete=True,actual_candidate_updates=1600,independent_cross_process_replay_updates=updates,all_losses_tokens_rng_final_weights_optimizer_exact=True,all_initial_final_optimizer_archives_verified=4,all_path_contexts_independently_checked=len(pairs)*48,scalar_chain_likelihood_checked=96,reference_margin_zero_and_gradient_active_both_seeds=True,all_draws_TRAIN_only_and_exactly_rebuilt=True,full_observed_history_progress_preserved=True,independent_raw_curve_queries=curvequeries,max_curve_NLL_delta=maxerror,independent_scalar_repeat_decisions=decisions,native_F5_pairs_checked=checked,selected_native_pairs_regenerated_exact=regen,exact64_pairs_checked=extchecked,selected_exact64_pairs_regenerated_exact=extregen,other_pairs_not_independently_regenerated=True,installed=False,musicality_verified=False))
if __name__=='__main__':main()
