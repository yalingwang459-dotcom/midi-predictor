"""Complete matched-source replay; verify provenance, quantity matching and unchanged decoding."""
import gzip,hashlib,io,json,sys,tarfile,importlib.util,collections,math
from pathlib import Path
from fractions import Fraction as Q
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def module(name,file):
 sp=importlib.util.spec_from_file_location(name,ROOT/file);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
n=module('trial389','scripts/train-full-melody-v389.py');previous=module('checks375','scripts/verify-direct-anchor-v375.py');v=previous.v
from training.history_window_v383 import make,source_features

def check128(model,report,vocab,cases):
 import itertools
 info=report['exact128'];path=n.A/info['archive'];assert n.sha(path)==info['sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));short={x['name']:x for x in json.loads(gzip.decompress((n.A/report['exact64']['archive']).read_bytes()))};maximum=same=ab=0;count=0
 assert len(rows)==info['cases']==55 and info['notes_each']==128 and len({x['name'] for x in rows})==55
 for row in rows:
  ps=[x['on']['pitch'] for x in row['pairs']];assert len(ps)==128 and row['pairs'][:64]==short[row['name']]['pairs'];assert row['flags']==v.v.v.v.flags(ps) and row['visible']==v.v.v.v.checks.independent_visible([x['pitch'] for x in cases[row['name']]['events'][::2]],ps);maximum=max(maximum,max(len(list(g)) for _,g in itertools.groupby(ps)));same+=int(row['flags']['same8']);ab+=int(row['flags']['alternating8'])
  for z in row['pairs']:
   a,b=z['on'],z['off'];assert a['inst']==b['inst']==1 and a['pitch']==b['pitch'] and 0<=a['pitch']<128 and a['vel']>0 and b['vel']==0 and a['time']>=0 and b['time']>0;count+=1
 cycles=n.rt.recurrence(rows,cases,model.window);assert cycles==info['cycles'] and len(cycles)==info['exact_input_cycle_cases'] and maximum==info['max_generated_same'] and same==info['Same8'] and ab==info['AB8'];torch.set_num_threads(1)
 for row in (rows[0],rows[-1],next(x for x in rows if x['name']=='short2-input9-stream17')):assert n.p.e.attach(n.rt.generate(model,cases[row['name']],vocab,'greedy',128),cases[row['name']])==row
 return count,384

def main():
 records,vocab,tensors,old_count,*_=n.p.e.setup();protocol=json.loads((n.R/'full-melody-v389-protocol.json').read_text())
 for key,file in [('implementation_sha256','scripts/train-full-melody-v389.py'),('model_helper_sha256','training/history_window_v383.py'),('runtime_helper_sha256','scripts/window-history-runtime-v383.py')]:assert protocol[key]==n.sha(ROOT/file)
 assert protocol['melody_helper_sha256']==n.sha(ROOT/'training/full_melody_v389.py') and protocol['melody_verification_sha256']==n.sha(n.R/'instrumental-history-v388-verification.json')
 assert protocol['source_verification_sha256']==n.sha(n.R/'long-history-v382-verification.json') and json.loads((n.R/'long-history-v382-verification.json').read_text())['complete'];assert protocol['preflight_sha256']==n.sha(n.R/'full-melody-v389-preflight.json')
 fp=ROOT/'training/research-archives/long-history-v382/rows.json.gz';assert n.sha(fp)==protocol['data_sha256'];corpus=json.loads(gzip.decompress(fp.read_bytes()));bank={w:source_features(corpus,w) for w in (16,64)};old_corpus=[x for x in corpus if isinstance(x['source_position'],int)];new_corpus=[x for x in corpus if not isinstance(x['source_position'],int)];old_views,old_f=n.initial_views(old_corpus);new_views,new_f=n.initial_views(new_corpus);_,good=n.oracle(old_views,old_f);_,new_good=n.oracle(new_views,new_f);sparse=old_views+new_views;byid={x['source_position']:j for j,x in enumerate(corpus)}
 for window,f in bank.items():
  for j,row in enumerate(corpus):
   h=row['input_full'][-window:];assert int(f['lengths'][j])==len(h) and f['pitch'][j,:len(h)].tolist()==[x['pitch'] for x in h] and int(f['target'][j])==row['positive'][0]['pitch']
   for k,x in enumerate(h):
    expected=torch.tensor([math.log1p(float(Q(x['duration_quarters']))),0 if k==0 else math.log1p(float(Q(x['wait_quarters']))),x['velocity']/127]);assert torch.equal(f['numeric'][j,k],expected);assert int(f['interval'][j,k])==(255 if k==0 else x['pitch']-h[k-1]['pitch']+127)
   assert torch.allclose(f['progress'][j],torch.tensor(v.v.manual_progress(row['input_full'])),atol=2e-6,rtol=0)
 assert torch.equal(bank[16]['target'],bank[64]['target']) and torch.equal(bank[16]['progress'],bank[64]['progress'])
 mp=ROOT/'training/research-archives/instrumental-history-v388/rows.json.gz';assert n.sha(mp)==protocol['melody_data_sha256'];mr=json.loads(gzip.decompress(mp.read_bytes()));mb={};my=None
 for w in (16,64):mb[w],my=n.melody_features(mr,vocab,w)
 sourceids=[old_count+x['source_position']*6+5 for x in mr];assert len(mr)==19783 and torch.equal(my,tensors['y'][sourceids]) and all(records[i]['metadata']['split']=='train' for i in sourceids)
 for key in ('pitch','interval','numeric'):assert torch.equal(mb[16][key][:,:16],tensors[key][sourceids])
 assert torch.equal(mb[16]['progress'],mb[64]['progress'])
 for j,row in enumerate(mr):
  h=row['input'];assert int(mb[64]['lengths'][j])==len(h) and mb[64]['pitch'][j,:len(h)].tolist()==[x['pitch'] for x in h]
  for k,x in enumerate(h):
   expected=torch.tensor([math.log1p(float(Q(x['duration_quarters']))),0 if k==0 else math.log1p(float(Q(x['wait_quarters']))),x['velocity']/127]);assert torch.equal(mb[64]['numeric'][j,k],expected) and int(mb[64]['interval'][j,k])==(255 if k==0 else x['pitch']-h[k-1]['pitch']+127)
 pp=ROOT/'training/research-archives/shared-pairs-v366/pairs.json.gz';assert n.sha(pp)==protocol['pair_sha256'];pairs=json.loads(gzip.decompress(pp.read_bytes()));features=[n.paths(x) for x in pairs];prep=json.loads((n.R/'real-future-v361-preparation.json').read_text());path=n.p.p.chain.A/prep['rows_archive'];assert n.sha(path)==prep['rows_sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));dp=n.A/'draws.json.gz';assert n.sha(dp)==protocol['draws_sha256'];draws=json.loads(gzip.decompress(dp.read_bytes()));original=json.loads((n.R/'solo-expansion-v340-draws.json').read_text());raw=v.v.v.raw_curves(records);nativeproto=json.loads((n.R/'macro-native-v325-protocol.json').read_text());cases={x['name']:x for x in nativeproto['cases']};f5cases={x['name']:x for x in n.p.p.n.f5_cases()};v.n.A=n.A;v.v.n.A=n.A;v.n.n.generate=n.rt.generate;v.v.n.generate=n.rt.generate;index=json.loads((n.R/'full-melody-v389-training.json').read_text());prepared={};reports=[];exposures={};updates=curves=decisions=checked=regen=extended=extregen=deepchecked=deepregen=0;maxerror=0.
 for seed in (17,29):
  d=draws[str(seed)];assert all(len(d[k])==400 for k in ('main','extra','queries','pairs','coverage','melody'));assert d['main']==[x['expanded'] for x in original[str(seed)][592:992]] and d['extra']==n.p.p.n.p.prior.p.extra_draws(records,tensors,seed+48000)[:400] and d['queries']==n.p.p.future_draws(rows,seed+40000)[:400] and d['pairs']==n.b.pair_draws(pairs,seed+32000)[:400];assert all(records[i]['metadata']['split']=='train' for batch in d['main'] for i in batch) and all(records[i]['metadata']['split']=='train' for batch in d['extra'] for i in batch['ids'])
  for q in d['queries']:assert len({rows[j]['group'] for j in q['rows']})==5 and all(records[old_count+rows[j]['source_position']*6+5]['metadata']['split']=='train' for j in q['rows'])
  _,mixed=n.base.paired_draws(old_views,new_views,seed+9000);assert d['coverage']==[[byid[sparse[j]['source_position']] for j in batch] for batch in mixed[:400]];flat=[j for batch in d['coverage'] for j in batch];exposures[str(seed)]=dict(queries=len(flat),unique_positions=len(set(flat)),longer_than16_queries=sum(len(corpus[j]['input_full'])>16 for j in flat),observed_tokens={str(w):int(bank[w]['lengths'][flat].sum()) for w in (16,64)})
  assert d['melody']==n.melody_draws(mr,seed)
  for batch in d['melody']:assert collections.Counter(mr[j]['group'] for j in batch)=={g:5 for g in sorted({x['group'] for x in mr})}
  exposures[str(seed)]['melody']=dict(queries=10000,unique_positions=len({j for batch in d['melody'] for j in batch}),groups=dict(collections.Counter(mr[j]['group'] for batch in d['melody'] for j in batch)),longer_than16_queries=sum(mr[j]['observed_note_count']>16 for batch in d['melody'] for j in batch),kinds=dict(collections.Counter(mr[j]['kind'] for batch in d['melody'] for j in batch)),tokens={str(w):sum(int(mb[w]['lengths'][batch].sum()) for batch in d['melody']) for w in (16,64)})
  pr=json.loads((n.R/f'history-window-v383-long-{seed}.json').read_text());benchmark=json.loads((n.R/f'trajectory-preference-v367-preference-{seed}.json').read_text());assert protocol['parents'][str(seed)]==n.sha(n.R/f'history-window-v383-long-{seed}.json') and protocol['benchmarks'][str(seed)]==n.sha(n.R/f'trajectory-preference-v367-preference-{seed}.json');path=n.PARENT/pr['archive'];assert n.sha(path)==pr['archive_sha256']
  with tarfile.open(path) as tf:state=load(tf.extractfile('model.safetensors').read())
  parent=make(vocab,state,seed,64);parent.eval();torch.set_num_threads(4)
  with torch.inference_mode():reference=[n.scores(parent,x).clone() for x in features]
  assert [x.tolist() for x in reference]==json.loads((n.A/f'reference-{seed}.json').read_text());prepared[seed]=(state,reference,benchmark);print('SOURCE_AND_DRAWS_VERIFIED',seed,exposures[str(seed)],flush=True)
 for item in index['results']:
  r=json.loads((n.R/item['report']).read_text());reports.append(r);assert r['protocol_sha256']==n.sha(n.R/'full-melody-v389-protocol.json') and r['reference_sha256']==n.sha(n.A/f"reference-{r['seed']}.json");path=n.A/r['archive'];assert n.sha(path)==r['archive_sha256']
  with tarfile.open(path) as tf:ib=tf.extractfile('initial.safetensors').read();wb=tf.extractfile('model.safetensors').read();ob=tf.extractfile('optimizer.pt').read()
  assert hashlib.sha256(ib).hexdigest()==r['initial_sha256'] and hashlib.sha256(wb).hexdigest()==r['weights_sha256'] and hashlib.sha256(ob).hexdigest()==r['optimizer_sha256'];state,ref,benchmark=prepared[r['seed']];n.p.e.c.t.b.t.role.same_tree(state,load(ib));m=make(vocab,state,r['seed'],r['window']);d=draws[str(r['seed'])];opt,trace=n.train_run(m,tensors,old_count,d,rows,features,ref,r['seed'],r['arm'],bank[64],mb[r['melody_window']],my,expected=r);updates+=400;saved=torch.load(io.BytesIO(ob),map_location='cpu',weights_only=True)
  for k in trace:assert saved[k]==r[k]
  assert saved['step']==400 and torch.equal(torch.get_rng_state(),saved['rng']);n.p.e.c.t.b.t.role.same_tree(m.state_dict(),load(wb));n.p.e.c.t.b.t.role.same_tree(opt.state_dict(),saved['optimizer']);assert torch.equal(m.generic_weight,state['generic_weight']);assert all(int(x['step'])==400 for x in saved['optimizer']['state'].values());assert all(abs(z-(b+.25*(x+c+fu+ml)+.1*pos+.5*pref+ce))<4e-6 for z,b,x,c,fu,pos,pref,ce,ml in zip(r['losses'],r['base_losses'],r['extra_losses'],r['current_losses'],r['future_losses'],r['positive_losses'],r['preference_losses'],r['coverage_losses'],r['melody_losses']));assert n.p.e.source_scores(m,records,tensors,old_count)==r['source'];assert n.p.p.n.p.prior.p.previous.oldtrial.cohorts(m,records,tensors)==r['repeat_confusion'];decisions+=v.v.v.scalar.independent_confusion(m,records,tensors,r['repeat_confusion']);a,b=v.v.v.verify_curve(m,raw,r['length_curve'],r['source']);curves+=a;maxerror=max(maxerror,b);n.p.A=n.A;assert n.p.maximum(r['native'])==r['max_generated_same'];torch.set_num_threads(4);assert n.fit(m,old_f,old_views,good)==r['anchor_fit'] and n.fit(m,new_f,new_views,new_good)==r['new_source_fit'];previous.independent_fit(m,old_f,old_views,good,r['anchor_fit']);previous.independent_fit(m,new_f,new_views,new_good,r['new_source_fit']);fail=n.p.p.n.gates(r['source'],r['native'],r['F5'],r['length_curve'],dict(cases24=r['exact64']['cases24']),benchmark,r['max_generated_same'])
  if r['anchor_fit']['L16/repeat_exit/unambiguous']['exact_pitch']/271<.7:fail.append('anchor_TRAIN/unambiguous_exit70')
  if r['anchor_fit']['L16/repeat_continue/unambiguous']['exact_pitch']/66<.9:fail.append('anchor_TRAIN/unambiguous_continue90')
  if r['exact64']['Same8']>0:fail.append('exact64/greedySame8_nonzero')
  if r['exact64']['AB8']>0:fail.append('exact64/greedyAB8_nonzero')
  if r['exact64']['AB8']>benchmark['exact64']['AB8']:fail.append('exact64/AB8_regression')
  if r['exact128']['Same8']>0:fail.append('exact128/greedySame8_nonzero')
  if r['exact128']['AB8']>0:fail.append('exact128/greedyAB8_nonzero')
  if r['exact128']['exact_input_cycle_cases']>0:fail.append('exact128/exact_input_cycles')
  assert r['window']==64 and r['melody_window']==(16 if r['arm']=='control' else 64) and sum(x.numel() for x in m.parameters())==1372192;assert fail==r['failures'] and (not fail)==r['passes_local_gates'];a,b=v.v.native_check(m,r['native'],cases,vocab);checked+=a;regen+=b;a,b=v.v.native_check(m,r['F5'],f5cases,vocab,True);checked+=a;regen+=b;a,b=v.extended_check(m,r['exact64'],r['native'],vocab,cases);extended+=a;extregen+=b;a,b=check128(m,r,vocab,cases);deepchecked+=a;deepregen+=b;print('VERIFIED',r['label'],flush=True)
 comparisons=[]
 for seed in (17,29):
  a=next(x for x in reports if x['seed']==seed and x['arm']=='long');c=next(x for x in reports if x['seed']==seed and x['arm']=='control');comparisons.append(dict(seed=seed,long_vs_control=n.p.e.compare(a['source'],a['native'],c['source'],c['native']),same_source_targets=True,identical_rng_traces=a['rng_sha256']==c['rng_sha256'],tokens_intentionally_differ=a['input_tokens']!=c['input_tokens']))
 assert comparisons==index['comparisons'] and updates==1600 and checked==17568 and extended==14080 and deepchecked==28160 and deepregen==1536
 n.write(n.R/'full-melody-v389-verification.json',dict(complete=True,actual_candidate_updates=1600,independent_cross_process_replay_updates=updates,all_losses_tokens_rng_final_weights_optimizer_exact=True,all_initial_final_optimizer_archives_verified=4,source_contexts_checked=2*len(corpus),source_fit_queries_independently_checked=4*(len(old_views)+len(new_views)),same_actual_source_target_and_full_repeat_progress_per_slot=True,only_new_melody_batch_valid_lengths_differ=True,both_native_windows64=True,all_repeat_anchor_contexts_identical64=True,melody_contexts_checked=39766,all19783_full_note_labels_verified=True,exposures=exposures,independent_raw_curve_queries=curves,max_curve_NLL_delta=maxerror,independent_scalar_repeat_decisions=decisions,native_F5_pairs_checked=checked,selected_native_pairs_regenerated_exact=regen,exact64_pairs_checked=extended,selected_exact64_pairs_regenerated_exact=extregen,exact128_pairs_checked=deepchecked,selected_exact128_pairs_regenerated_exact=deepregen,other_final_pairs_not_independently_regenerated=True,installed=False,musicality_verified=False))
if __name__=='__main__':main()
