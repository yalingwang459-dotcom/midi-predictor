"""Complete matched-source replay; verify provenance, quantity matching and unchanged decoding."""
import gzip,hashlib,io,json,sys,tarfile,importlib.util,collections,math
from pathlib import Path
from fractions import Fraction as Q
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def module(name,file):
 sp=importlib.util.spec_from_file_location(name,ROOT/file);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
n=module('trial386','scripts/train-early-readout-v386.py');previous=module('checks375','scripts/verify-direct-anchor-v375.py');v=previous.v
from training.early_readout_v386 import make
from training.history_window_v383 import source_features

def manual_readout(model,features):
 from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence
 q={k:x[:73] for k,x in features.items() if k!='target'};model.eval();torch.set_num_threads(4)
 with torch.inference_mode():
  p,i,num,l=[q[k] for k in ('pitch','interval','numeric','lengths')];positions=(torch.arange(64)[None]-(l[:,None]-16).clamp_min(0)).remainder(16);x=model.input(torch.cat([model.pitch_emb(p),model.interval_emb(i),model.numeric(num)],-1)).tanh()+model.position(positions);packed,h=model.rnn(pack_padded_sequence(x,l,batch_first=True,enforce_sorted=False));out,_=pad_packed_sequence(packed,batch_first=True,total_length=64);means=torch.stack([out[j,:int(length)-16].mean(0) if model.arm=='memory' and int(length)>16 else h[-1,j] for j,length in enumerate(l)]);expected=h[-1]+means@model.memory_readout.weight.T+model.progress(q['progress']);assert torch.allclose(model.encode_base(**q),expected,atol=2e-6,rtol=0)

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
 records,vocab,tensors,old_count,*_=n.p.e.setup();protocol=json.loads((n.R/'early-readout-v386-protocol.json').read_text())
 for key,file in [('implementation_sha256','scripts/train-early-readout-v386.py'),('model_helper_sha256','training/early_readout_v386.py'),('runtime_helper_sha256','scripts/window-history-runtime-v383.py')]:assert protocol[key]==n.sha(ROOT/file)
 assert protocol['memory_audit_sha256']==n.sha(n.R/'memory-path-v385-audit.json')
 assert protocol['source_verification_sha256']==n.sha(n.R/'long-history-v382-verification.json') and json.loads((n.R/'long-history-v382-verification.json').read_text())['complete'];assert protocol['preflight_sha256']==n.sha(n.R/'early-readout-v386-preflight.json')
 fp=ROOT/'training/research-archives/long-history-v382/rows.json.gz';assert n.sha(fp)==protocol['data_sha256'];corpus=json.loads(gzip.decompress(fp.read_bytes()));bank={w:source_features(corpus,w) for w in (16,64)};old_corpus=[x for x in corpus if isinstance(x['source_position'],int)];new_corpus=[x for x in corpus if not isinstance(x['source_position'],int)];old_views,old_f=n.initial_views(old_corpus);new_views,new_f=n.initial_views(new_corpus);_,good=n.oracle(old_views,old_f);_,new_good=n.oracle(new_views,new_f);sparse=old_views+new_views;byid={x['source_position']:j for j,x in enumerate(corpus)}
 for window,f in bank.items():
  for j,row in enumerate(corpus):
   h=row['input_full'][-window:];assert int(f['lengths'][j])==len(h) and f['pitch'][j,:len(h)].tolist()==[x['pitch'] for x in h] and int(f['target'][j])==row['positive'][0]['pitch']
   for k,x in enumerate(h):
    expected=torch.tensor([math.log1p(float(Q(x['duration_quarters']))),0 if k==0 else math.log1p(float(Q(x['wait_quarters']))),x['velocity']/127]);assert torch.equal(f['numeric'][j,k],expected);assert int(f['interval'][j,k])==(255 if k==0 else x['pitch']-h[k-1]['pitch']+127)
   assert torch.allclose(f['progress'][j],torch.tensor(v.v.manual_progress(row['input_full'])),atol=2e-6,rtol=0)
 assert torch.equal(bank[16]['target'],bank[64]['target']) and torch.equal(bank[16]['progress'],bank[64]['progress'])
 pp=ROOT/'training/research-archives/shared-pairs-v366/pairs.json.gz';assert n.sha(pp)==protocol['pair_sha256'];pairs=json.loads(gzip.decompress(pp.read_bytes()));features=[n.paths(x) for x in pairs];prep=json.loads((n.R/'real-future-v361-preparation.json').read_text());path=n.p.p.chain.A/prep['rows_archive'];assert n.sha(path)==prep['rows_sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));dp=n.A/'draws.json.gz';assert n.sha(dp)==protocol['draws_sha256'];draws=json.loads(gzip.decompress(dp.read_bytes()));original=json.loads((n.R/'solo-expansion-v340-draws.json').read_text());raw=v.v.v.raw_curves(records);nativeproto=json.loads((n.R/'macro-native-v325-protocol.json').read_text());cases={x['name']:x for x in nativeproto['cases']};f5cases={x['name']:x for x in n.p.p.n.f5_cases()};v.n.A=n.A;v.v.n.A=n.A;v.n.n.generate=n.rt.generate;v.v.n.generate=n.rt.generate;index=json.loads((n.R/'early-readout-v386-training.json').read_text());prepared={};reports=[];exposures={};updates=curves=decisions=checked=regen=extended=extregen=deepchecked=deepregen=0;maxerror=0.
 for seed in (17,29):
  d=draws[str(seed)];assert all(len(d[k])==400 for k in ('main','extra','queries','pairs','coverage'));assert d['main']==[x['expanded'] for x in original[str(seed)][192:592]] and d['extra']==n.p.p.n.p.prior.p.extra_draws(records,tensors,seed+44000)[:400] and d['queries']==n.p.p.future_draws(rows,seed+36000)[:400] and d['pairs']==n.b.pair_draws(pairs,seed+28000)[:400];assert all(records[i]['metadata']['split']=='train' for batch in d['main'] for i in batch) and all(records[i]['metadata']['split']=='train' for batch in d['extra'] for i in batch['ids'])
  for q in d['queries']:assert len({rows[j]['group'] for j in q['rows']})==5 and all(records[old_count+rows[j]['source_position']*6+5]['metadata']['split']=='train' for j in q['rows'])
  _,mixed=n.base.paired_draws(old_views,new_views,seed+7000);assert d['coverage']==[[byid[sparse[j]['source_position']] for j in batch] for batch in mixed[:400]];flat=[j for batch in d['coverage'] for j in batch];exposures[str(seed)]=dict(queries=len(flat),unique_positions=len(set(flat)),longer_than16_queries=sum(len(corpus[j]['input_full'])>16 for j in flat),observed_tokens={str(w):int(bank[w]['lengths'][flat].sum()) for w in (16,64)})
  pr=json.loads((n.R/f'history-window-v383-long-{seed}.json').read_text());benchmark=json.loads((n.R/f'trajectory-preference-v367-preference-{seed}.json').read_text());assert protocol['parents'][str(seed)]==n.sha(n.R/f'history-window-v383-long-{seed}.json') and protocol['benchmarks'][str(seed)]==n.sha(n.R/f'trajectory-preference-v367-preference-{seed}.json');path=n.PARENT/pr['archive'];assert n.sha(path)==pr['archive_sha256']
  with tarfile.open(path) as tf:state=load(tf.extractfile('model.safetensors').read())
  state={k:x.detach().clone() for k,x in make(vocab,state,seed,'control').state_dict().items()};assert torch.count_nonzero(state['memory_readout.weight'])==0;parent=make(vocab,state,seed,'control');parent.eval();torch.set_num_threads(4)
  with torch.inference_mode():reference=[n.scores(parent,x).clone() for x in features]
  assert [x.tolist() for x in reference]==json.loads((n.A/f'reference-{seed}.json').read_text());prepared[seed]=(state,reference,benchmark);print('SOURCE_AND_DRAWS_VERIFIED',seed,exposures[str(seed)],flush=True)
 for item in index['results']:
  r=json.loads((n.R/item['report']).read_text());reports.append(r);assert r['protocol_sha256']==n.sha(n.R/'early-readout-v386-protocol.json') and r['reference_sha256']==n.sha(n.A/f"reference-{r['seed']}.json");path=n.A/r['archive'];assert n.sha(path)==r['archive_sha256']
  with tarfile.open(path) as tf:ib=tf.extractfile('initial.safetensors').read();wb=tf.extractfile('model.safetensors').read();ob=tf.extractfile('optimizer.pt').read()
  assert hashlib.sha256(ib).hexdigest()==r['initial_sha256'] and hashlib.sha256(wb).hexdigest()==r['weights_sha256'] and hashlib.sha256(ob).hexdigest()==r['optimizer_sha256'];state,ref,benchmark=prepared[r['seed']];n.p.e.c.t.b.t.role.same_tree(state,load(ib));m=make(vocab,state,r['seed'],r['arm']);d=draws[str(r['seed'])];opt,trace=n.train_run(m,tensors,old_count,d,rows,features,ref,r['seed'],r['arm'],bank[r['window']],expected=r);updates+=400;saved=torch.load(io.BytesIO(ob),map_location='cpu',weights_only=True)
  for k in trace:assert saved[k]==r[k]
  assert saved['step']==400 and torch.equal(torch.get_rng_state(),saved['rng']);n.p.e.c.t.b.t.role.same_tree(m.state_dict(),load(wb));n.p.e.c.t.b.t.role.same_tree(opt.state_dict(),saved['optimizer']);assert torch.equal(m.generic_weight,state['generic_weight']);assert all(int(x['step'])==400 for x in saved['optimizer']['state'].values());assert all(abs(z-(b+.25*(x+c+fu)+.1*pos+.5*pref+ce))<4e-6 for z,b,x,c,fu,pos,pref,ce in zip(r['losses'],r['base_losses'],r['extra_losses'],r['current_losses'],r['future_losses'],r['positive_losses'],r['preference_losses'],r['coverage_losses']));assert n.p.e.source_scores(m,records,tensors,old_count)==r['source'];assert n.p.p.n.p.prior.p.previous.oldtrial.cohorts(m,records,tensors)==r['repeat_confusion'];decisions+=v.v.v.scalar.independent_confusion(m,records,tensors,r['repeat_confusion']);a,b=v.v.v.verify_curve(m,raw,r['length_curve'],r['source']);curves+=a;maxerror=max(maxerror,b);n.p.A=n.A;assert n.p.maximum(r['native'])==r['max_generated_same'];torch.set_num_threads(4);assert n.fit(m,old_f,old_views,good)==r['anchor_fit'] and n.fit(m,new_f,new_views,new_good)==r['new_source_fit'];previous.independent_fit(m,old_f,old_views,good,r['anchor_fit']);previous.independent_fit(m,new_f,new_views,new_good,r['new_source_fit']);fail=n.p.p.n.gates(r['source'],r['native'],r['F5'],r['length_curve'],dict(cases24=r['exact64']['cases24']),benchmark,r['max_generated_same'])
  if r['anchor_fit']['L16/repeat_exit/unambiguous']['exact_pitch']/271<.7:fail.append('anchor_TRAIN/unambiguous_exit70')
  if r['anchor_fit']['L16/repeat_continue/unambiguous']['exact_pitch']/66<.9:fail.append('anchor_TRAIN/unambiguous_continue90')
  if r['exact64']['Same8']>0:fail.append('exact64/greedySame8_nonzero')
  if r['exact64']['AB8']>0:fail.append('exact64/greedyAB8_nonzero')
  if r['exact64']['AB8']>benchmark['exact64']['AB8']:fail.append('exact64/AB8_regression')
  if r['exact128']['Same8']>0:fail.append('exact128/greedySame8_nonzero')
  if r['exact128']['AB8']>0:fail.append('exact128/greedyAB8_nonzero')
  if r['exact128']['exact_input_cycle_cases']>0:fail.append('exact128/exact_input_cycles')
  assert float(m.memory_readout.weight.detach().norm())==r['readout_norm'] and r['readout_norm']>0;assert sum(x.numel() for x in m.parameters())==1437728;manual_readout(m,bank[64]);assert fail==r['failures'] and (not fail)==r['passes_local_gates'];a,b=v.v.native_check(m,r['native'],cases,vocab);checked+=a;regen+=b;a,b=v.v.native_check(m,r['F5'],f5cases,vocab,True);checked+=a;regen+=b;a,b=v.extended_check(m,r['exact64'],r['native'],vocab,cases);extended+=a;extregen+=b;a,b=check128(m,r,vocab,cases);deepchecked+=a;deepregen+=b;print('VERIFIED',r['label'],flush=True)
 comparisons=[]
 for seed in (17,29):
  a=next(x for x in reports if x['seed']==seed and x['arm']=='memory');c=next(x for x in reports if x['seed']==seed and x['arm']=='control');comparisons.append(dict(seed=seed,memory_vs_control=n.p.e.compare(a['source'],a['native'],c['source'],c['native']),same_source_targets=True,identical_rng_traces=a['rng_sha256']==c['rng_sha256'],identical_token_traces=a['input_tokens']==c['input_tokens']))
 assert all(x['identical_token_traces'] and x['identical_rng_traces'] for x in comparisons)
 assert comparisons==index['comparisons'] and updates==1600 and checked==17568 and extended==14080 and deepchecked==28160 and deepregen==1536
 n.write(n.R/'early-readout-v386-verification.json',dict(complete=True,actual_candidate_updates=1600,independent_cross_process_replay_updates=updates,all_losses_tokens_rng_final_weights_optimizer_exact=True,all_initial_final_optimizer_archives_verified=4,source_contexts_checked=2*len(corpus),source_fit_queries_independently_checked=4*(len(old_views)+len(new_views)),same_actual_source_target_and_full_repeat_progress_per_slot=True,both_actual64_histories_tokens_and_rng_matched=True,matched_extra_parameters_each=65536,exposures=exposures,independent_raw_curve_queries=curves,max_curve_NLL_delta=maxerror,independent_scalar_repeat_decisions=decisions,native_F5_pairs_checked=checked,selected_native_pairs_regenerated_exact=regen,exact64_pairs_checked=extended,selected_exact64_pairs_regenerated_exact=extregen,exact128_pairs_checked=deepchecked,selected_exact128_pairs_regenerated_exact=deepregen,other_final_pairs_not_independently_regenerated=True,installed=False,musicality_verified=False))
if __name__=='__main__':main()
