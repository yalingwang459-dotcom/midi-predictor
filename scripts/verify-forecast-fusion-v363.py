"""Independent replay of equal-capacity causal forecast/generic/zero readout controls."""
import gzip,hashlib,importlib.util,io,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load,load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('trial',ROOT/'scripts/train-forecast-fusion-v363.py');n=importlib.util.module_from_spec(sp);sp.loader.exec_module(n)
vp=importlib.util.spec_from_file_location('checks',ROOT/'scripts/verify-real-future-v362.py');v=importlib.util.module_from_spec(vp);vp.loader.exec_module(v)
from training.forecast_fusion_v363 import make
from training.authentic_lengths_v350 import crop

def main():
 records,vocab,tensors,old_count,*_=n.e.setup();protocol=json.loads((n.R/'forecast-fusion-v363-protocol.json').read_text());assert protocol['implementation_sha256']==n.sha(ROOT/'scripts/train-forecast-fusion-v363.py') and protocol['model_sha256']==n.sha(ROOT/'training/forecast_fusion_v363.py');assert protocol['future_data_sha256']==n.sha(n.R/'real-future-v361-preparation.json');prep=json.loads((n.R/'real-future-v361-preparation.json').read_text());path=n.p.chain.A/prep['rows_archive'];assert n.sha(path)==prep['rows_sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));prior=json.loads((n.R/'real-future-v362-verification.json').read_text());assert prior['complete'] and prior['real_source_future_links_verified']==429048 and prior['source_future_positions']==len(rows)==17877
 path=n.A/'draws.json.gz';assert n.sha(path)==protocol['draws_sha256'];draws=json.loads(gzip.decompress(path.read_bytes()));original=json.loads((n.R/'solo-expansion-v340-draws.json').read_text());raw=v.v.v.raw_curves(records);np=json.loads((n.R/'macro-native-v325-protocol.json').read_text());cases={x['name']:x for x in np['cases']};f5cases={x['name']:x for x in n.p.n.f5_cases()};v.n.A=n.A;v.v.n.A=n.A;prepared={};updates=pairs=regen=extpairs=extregen=curvequeries=decisions=0;maxerror=0.
 for seed in (17,29):
  d=draws[str(seed)];assert len(d['main'])==len(d['extra'])==len(d['queries'])==400;assert d['main']==[x['expanded'] for x in original[str(seed)][648:1048]] and d['extra']==n.p.n.p.prior.p.extra_draws(records,tensors,seed+12000)[:400] and d['queries']==n.p.future_draws(rows,seed+4000)[:400]
  assert all(records[i]['metadata']['split']=='train' for row in d['main'] for i in row);assert all(records[i]['metadata']['split']=='train' for row in d['extra'] for i in row['ids'])
  for q in d['queries']:
   assert len({rows[j]['group'] for j in q['rows']})==5
   for j in q['rows']:assert records[old_count+rows[j]['source_position']*6+5]['metadata']['split']=='train'
  parent=json.loads((n.R/f'real-future-v362-future-{seed}.json').read_text());assert protocol['parents'][str(seed)]==n.sha(n.R/f'real-future-v362-future-{seed}.json');path=ROOT/'training/research-archives/real-future-v362'/parent['archive'];assert n.sha(path)==parent['archive_sha256']
  with tarfile.open(path) as tf:old=load(tf.extractfile('model.safetensors').read())
  initial=load_file(str(n.C/f'seed{seed}-initial.safetensors'));assert int(torch.count_nonzero(initial['fusion.weight']))==0;assert all(torch.equal(x,initial[k]) for k,x in old.items());fresh=make(vocab,old,seed,'forecast');n.e.c.t.b.t.role.same_tree(fresh.state_dict(),initial)
  ids=list(range(0,len(records),max(1,len(records)//512)));f={k:tensors[k][ids] for k in ('pitch','interval','numeric','lengths')};fresh.eval();torch.set_num_threads(4)
  with torch.inference_mode():
   hb=fresh.encode_base(**f);last=f['pitch'][torch.arange(len(ids)),f['lengths']-1]
   for mode in ('zero','generic','forecast'):
    fresh.mode=mode;assert torch.equal(fresh.fuse(hb,last),hb)
   ff,gg=fresh.connection_features(hb,last);assert ff.shape==gg.shape==(len(ids),512) and torch.isfinite(ff).all() and torch.isfinite(gg).all()
  fresh.mode='forecast';assert n.e.source_scores(fresh,records,tensors,old_count)==parent['source'];a,b=v.v.v.verify_curve(fresh,raw,parent['length_curve'],parent['source']);curvequeries+=a;maxerror=max(maxerror,b);prepared[seed]=(initial,d,parent);print('NEUTRAL_AND_CAUSAL_FEATURES_VERIFIED',seed,flush=True)
 reports=[];index=json.loads((n.R/'forecast-fusion-v363-training.json').read_text())
 for item in index['results']:
  r=json.loads((n.R/item['report']).read_text());reports.append(r);assert r['protocol_sha256']==n.sha(n.R/'forecast-fusion-v363-protocol.json');path=n.A/r['archive'];assert n.sha(path)==r['archive_sha256']
  with tarfile.open(path) as tf:ib=tf.extractfile('initial.safetensors').read();wb=tf.extractfile('model.safetensors').read();ob=tf.extractfile('optimizer.pt').read()
  assert hashlib.sha256(ib).hexdigest()==r['initial_sha256'] and hashlib.sha256(wb).hexdigest()==r['weights_sha256'] and hashlib.sha256(ob).hexdigest()==r['optimizer_sha256'];initial,d,parent=prepared[r['seed']];n.e.c.t.b.t.role.same_tree(initial,load(ib));model=make(vocab,initial,r['seed'],r['arm']);opt,trace=n.train_run(model,tensors,old_count,d,rows,r['seed'],expected=r);updates+=400;saved=torch.load(io.BytesIO(ob),map_location='cpu',weights_only=True)
  for key in trace:assert saved[key]==r[key]
  assert saved['step']==400 and torch.equal(torch.get_rng_state(),saved['rng']);n.e.c.t.b.t.role.same_tree(model.state_dict(),load(wb));n.e.c.t.b.t.role.same_tree(opt.state_dict(),saved['optimizer']);assert torch.equal(model.generic_weight,initial['generic_weight']);assert float(model.fusion.weight.detach().norm())==r['fusion_weight_norm'];assert (r['fusion_weight_norm']>0)==(r['arm']!='zero');assert all(abs(z-(b+.25*(e+c+f)))<3e-6 for z,b,e,c,f in zip(trace['losses'],trace['base_losses'],trace['extra_losses'],trace['current_losses'],trace['future_losses']))
  assert n.e.source_scores(model,records,tensors,old_count)==r['source'];assert n.p.n.p.prior.p.previous.oldtrial.cohorts(model,records,tensors)==r['repeat_confusion'];decisions+=v.v.v.scalar.independent_confusion(model,records,tensors,r['repeat_confusion']);a,b=v.v.v.verify_curve(model,raw,r['length_curve'],r['source']);curvequeries+=a;maxerror=max(maxerror,b);assert n.maximum(r['native'])==r['max_generated_same'];fail=n.p.n.gates(r['source'],r['native'],r['F5'],r['length_curve'],dict(cases24=r['exact64']['cases24']),parent,r['max_generated_same'])
  if r['exact64']['AB8']>parent['exact64']['AB8']:fail.append('exact64/AB8_regression')
  assert fail==r['failures'] and (not fail)==r['passes_local_gates'];a,b=v.v.native_check(model,r['native'],cases,vocab);pairs+=a;regen+=b;a,b=v.v.native_check(model,r['F5'],f5cases,vocab,True);pairs+=a;regen+=b;a,b=v.extended_check(model,r['exact64'],r['native'],vocab,cases);extpairs+=a;extregen+=b;print('VERIFIED',r['label'],flush=True)
 comparisons=[]
 for seed in (17,29):
  t=next(x for x in reports if x['seed']==seed and x['arm']=='forecast');controls=[x for x in reports if x['seed']==seed and x['arm']!='forecast'];comparisons.append(dict(seed=seed,forecast_vs_controls={x['arm']:n.e.compare(t['source'],t['native'],x['source'],x['native']) for x in controls},identical_token_traces=all(x['input_tokens']==t['input_tokens'] for x in controls),identical_rng_traces=all(x['rng_sha256']==t['rng_sha256'] for x in controls)))
 assert comparisons==index['comparisons'] and updates==2400 and pairs==26352 and regen==1584 and extpairs==21120 and extregen==1152 and curvequeries==226176 and decisions==3960
 n.write(n.R/'forecast-fusion-v363-verification.json',dict(complete=True,actual_candidate_updates=2400,independent_cross_process_replay_updates=updates,all_losses_tokens_rng_final_weights_optimizer_exact=True,all_initial_final_optimizer_archives_verified=6,all_draws_TRAIN_only_group_balanced_and_exactly_rebuilt=True,initial_current_outputs_neutral_all_three_modes=True,frozen_generic_buffers_exact=True,zero_fusion_unchanged_active_fusions_learned=True,causal_forecasts_computed_from_base_hidden_not_future_labels=True,independent_raw_curve_queries=curvequeries,max_curve_NLL_delta=maxerror,independent_scalar_repeat_decisions=decisions,native_F5_pairs_checked=pairs,selected_native_pairs_regenerated_exact=regen,exact64_pairs_checked=extpairs,selected_exact64_pairs_regenerated_exact=extregen,other_pairs_not_independently_regenerated=True,installed=False,musicality_verified=False))
if __name__=='__main__':main()
