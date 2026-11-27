"""Independent complete replay of refreshed loop collection and persistent-optimizer trial."""
import gzip,hashlib,io,json,sys,tarfile
from pathlib import Path
from fractions import Fraction as Q
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import importlib.util
def module(name,file):
 sp=importlib.util.spec_from_file_location(name,ROOT/file);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
n=module('trial369','scripts/train-refresh-negative-v369.py');v=module('checks362','scripts/verify-real-future-v362.py');old=module('checks367','scripts/verify-trajectory-preference-v367.py')
from training.forecast_fusion_v363 import make

def check_events(events,pairs,arm):
 bank=[dict(x) for x in pairs];checked=contexts=0;counts=[]
 for event in events:
  assert event['step'] in (0,200) and event['arm']==arm and len(event['rows'])==77;adopted=0
  for j,r in enumerate(event['rows']):
   pair=bank[j];assert r['index']==j and r['id']==pair['id'];trace=r['trace'];ps=[x['on']['pitch'] for x in trace['pairs']];assert len(ps)==24;longest=max(sum(1 for _ in g) for _,g in __import__('itertools').groupby(ps));ab=any(ps[k]!=ps[k+1] and all(ps[t]==ps[t-2] for t in range(k+2,k+16)) for k in range(9));assert r['flags']==dict(same16=longest>=16,alternating16=ab,longest_same=longest);assert r['adopted']==(arm=='refresh' and (longest>=16 or ab))
   for x in trace['pairs']:
    a,b=x['on'],x['off'];assert a['inst']==b['inst']==1 and a['pitch']==b['pitch'] and 0<=a['pitch']<128 and 0<a['vel']<=127 and b['vel']==0 and a['time']>=0 and b['time']>0;checked+=1
   if r['adopted']:
    notes=[dict(pitch=x['on']['pitch'],velocity=x['on']['vel'],duration_quarters=str(Q(str(x['off']['time']))*Q(4,3)),wait_quarters=str(Q(str(x['on']['time']))*Q(4,3))) for x in trace['pairs']];bank[j]=dict(pair,negative=notes,negative_pattern=r['flags']);old.independent_paths(bank[j],n.paths(bank[j]));contexts+=48;adopted+=1
   assert bank[j]['positive']==pairs[j]['positive'] and bank[j]['prefix']==pairs[j]['prefix']
  flags=[n.s.old.pattern([x['pitch'] for x in r['negative']]) for r in bank];counts.append(dict(step=event['step'],adopted=adopted,bank_same16=sum(x['same16'] for x in flags),bank_AB16=sum(x['alternating16'] for x in flags)))
 return checked,contexts,counts

def main():
 records,vocab,tensors,old_count,*_=n.p.e.setup();n.vocab_for_run=vocab;protocol=json.loads((n.R/'refresh-negative-v369-protocol.json').read_text());assert protocol['implementation_sha256']==n.sha(ROOT/'scripts/train-refresh-negative-v369.py') and protocol['prior_implementation_sha256']==n.sha(ROOT/'scripts/train-trajectory-preference-v367.py');assert protocol['source_verification_sha256']==n.sha(n.R/'shared-pairs-v366-verification.json');path=ROOT/'training/research-archives/shared-pairs-v366/pairs.json.gz';assert n.sha(path)==protocol['pair_sha256'];pairs=json.loads(gzip.decompress(path.read_bytes()));prep=json.loads((n.R/'real-future-v361-preparation.json').read_text());path=n.p.p.chain.A/prep['rows_archive'];assert n.sha(path)==prep['rows_sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));path=n.A/'draws.json.gz';assert n.sha(path)==protocol['draws_sha256'];draws=json.loads(gzip.decompress(path.read_bytes()));original=json.loads((n.R/'solo-expansion-v340-draws.json').read_text());raw=v.v.v.raw_curves(records);np=json.loads((n.R/'macro-native-v325-protocol.json').read_text());cases={x['name']:x for x in np['cases']};f5cases={x['name']:x for x in n.p.p.n.f5_cases()};v.n.A=n.A;v.v.n.A=n.A;index=json.loads((n.R/'refresh-negative-v369-training.json').read_text());prepared={};reports=[];updates=curvequeries=decisions=checked=regen=extchecked=extregen=eventpairs=eventcontexts=0;bankcoverage={};initial_rollouts={};maxerror=0.
 for seed in (17,29):
  d=draws[str(seed)];assert all(len(d[k])==400 for k in ('main','extra','queries','pairs'));assert d['main']==[x['expanded'] for x in original[str(seed)][296:696]];assert d['extra']==n.p.p.n.p.prior.p.extra_draws(records,tensors,seed+20000)[:400];assert d['queries']==n.p.p.future_draws(rows,seed+12000)[:400];assert d['pairs']==n.b.pair_draws(pairs,seed+4000);assert all(records[i]['metadata']['split']=='train' for batch in d['main'] for i in batch) and all(records[i]['metadata']['split']=='train' for batch in d['extra'] for i in batch['ids'])
  for q in d['queries']:assert len({rows[j]['group'] for j in q['rows']})==5 and all(records[old_count+rows[j]['source_position']*6+5]['metadata']['split']=='train' for j in q['rows'])
  pr=json.loads((n.R/f'trajectory-preference-v367-preference-{seed}.json').read_text());assert protocol['parents'][str(seed)]==n.sha(n.R/f'trajectory-preference-v367-preference-{seed}.json');path=n.b.A/pr['archive'];assert n.sha(path)==pr['archive_sha256']
  with tarfile.open(path) as tf:state=load(tf.extractfile('model.safetensors').read())
  prepared[seed]=(state,pr)
 for item in index['results']:
  r=json.loads((n.R/item['report']).read_text());reports.append(r);assert r['protocol_sha256']==n.sha(n.R/'refresh-negative-v369-protocol.json');path=n.A/r['archive'];assert n.sha(path)==r['archive_sha256']
  with tarfile.open(path) as tf:ib=tf.extractfile('initial.safetensors').read();wb=tf.extractfile('model.safetensors').read();ob=tf.extractfile('optimizer.pt').read()
  assert hashlib.sha256(ib).hexdigest()==r['initial_sha256'] and hashlib.sha256(wb).hexdigest()==r['weights_sha256'] and hashlib.sha256(ob).hexdigest()==r['optimizer_sha256'];path=n.A/r['refresh_events'];assert n.sha(path)==r['refresh_events_sha256'];events=json.loads(gzip.decompress(path.read_bytes()));assert [x['step'] for x in events]==[0,200] and all(x['seed']==r['seed'] for x in events);initial_rollouts[r['label']]=[(x['trace'],x['flags']) for x in events[0]['rows']];a,b,c=check_events(events,pairs,r['arm']);eventpairs+=a;eventcontexts+=b;bankcoverage[r['label']]=c;assert [x['adopted'] for x in c]==r['adopted_by_round'];state,pr=prepared[r['seed']];n.p.e.c.t.b.t.role.same_tree(state,load(ib));m=make(vocab,state,r['seed'],'forecast');parent=make(vocab,state,r['seed'],'forecast')
  for z in parent.parameters():z.requires_grad_(False)
  opt,trace,replayed_events=n.train_run(m,tensors,old_count,draws[str(r['seed'])],rows,pairs,parent,r['seed'],r['arm'],expected=r,expected_events=events);updates+=400;assert replayed_events==events;n.p.e.c.t.b.t.role.same_tree(parent.state_dict(),state);saved=torch.load(io.BytesIO(ob),map_location='cpu',weights_only=True)
  for k in trace:assert saved[k]==r[k]
  assert all(abs(z-(b+.25*(x+c+f)+.1*pos+.5*pref))<4e-6 for z,b,x,c,f,pos,pref in zip(r['losses'],r['base_losses'],r['extra_losses'],r['current_losses'],r['future_losses'],r['positive_losses'],r['preference_losses']));assert saved['step']==400 and torch.equal(torch.get_rng_state(),saved['rng']);n.p.e.c.t.b.t.role.same_tree(m.state_dict(),load(wb));n.p.e.c.t.b.t.role.same_tree(opt.state_dict(),saved['optimizer']);assert all(int(x['step'])==400 for x in saved['optimizer']['state'].values());assert torch.equal(m.generic_weight,state['generic_weight']);assert n.p.e.source_scores(m,records,tensors,old_count)==r['source'];assert n.p.p.n.p.prior.p.previous.oldtrial.cohorts(m,records,tensors)==r['repeat_confusion'];decisions+=v.v.v.scalar.independent_confusion(m,records,tensors,r['repeat_confusion']);a,b=v.v.v.verify_curve(m,raw,r['length_curve'],r['source']);curvequeries+=a;maxerror=max(maxerror,b);n.p.A=n.A;assert n.p.maximum(r['native'])==r['max_generated_same'];fail=n.p.p.n.gates(r['source'],r['native'],r['F5'],r['length_curve'],dict(cases24=r['exact64']['cases24']),pr,r['max_generated_same'])
  if r['exact64']['AB8']>pr['exact64']['AB8']:fail.append('exact64/AB8_regression')
  assert fail==r['failures'] and (not fail)==r['passes_local_gates'];a,b=v.v.native_check(m,r['native'],cases,vocab);checked+=a;regen+=b;a,b=v.v.native_check(m,r['F5'],f5cases,vocab,True);checked+=a;regen+=b;a,b=v.extended_check(m,r['exact64'],r['native'],vocab,cases);extchecked+=a;extregen+=b;print('VERIFIED',r['label'],flush=True)
 comparisons=[]
 for seed in (17,29):
  assert initial_rollouts[f'fixed-{seed}']==initial_rollouts[f'refresh-{seed}'];a=next(x for x in reports if x['seed']==seed and x['arm']=='refresh');b=next(x for x in reports if x['seed']==seed and x['arm']=='fixed');comparisons.append(dict(seed=seed,refresh_vs_fixed=n.p.e.compare(a['source'],a['native'],b['source'],b['native']),identical_token_traces=a['input_tokens']==b['input_tokens'],identical_rng_traces=a['rng_sha256']==b['rng_sha256']))
 assert index['comparisons']==comparisons and updates==1600 and eventpairs==14784 and checked==17568 and extchecked==14080 and all(x['identical_token_traces'] and x['identical_rng_traces'] for x in comparisons)
 n.write(n.R/'refresh-negative-v369-verification.json',dict(complete=True,actual_candidate_updates=1600,independent_cross_process_replay_updates=updates,all_losses_tokens_rng_final_weights_optimizer_exact=True,all_initial_final_optimizer_archives_verified=4,all_refresh_rollout_pairs_regenerated_exact=eventpairs,adopted_path_causal_contexts_independently_checked=eventcontexts,bank_coverage_by_round=bankcoverage,all_positive_source_contexts_and_targets_unchanged=True,own_parent_reference_models_unchanged=True,initial_preupdate_rollouts_exactly_match_between_arms=True,optimizer_state_persists_all400_steps=True,all_draws_TRAIN_only_and_exactly_rebuilt=True,independent_raw_curve_queries=curvequeries,max_curve_NLL_delta=maxerror,independent_scalar_repeat_decisions=decisions,native_F5_pairs_checked=checked,selected_native_pairs_regenerated_exact=regen,exact64_pairs_checked=extchecked,selected_exact64_pairs_regenerated_exact=extregen,other_final_pairs_not_independently_regenerated=True,installed=False,musicality_verified=False))
if __name__=='__main__':main()
