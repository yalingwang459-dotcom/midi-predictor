"""Verify real-source future labels, neutral inference and complete matched training replay."""
import gzip,hashlib,importlib.util,io,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load,load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('trial',ROOT/'scripts/train-real-future-v362.py');n=importlib.util.module_from_spec(sp);sp.loader.exec_module(n)
vp=importlib.util.spec_from_file_location('checks',ROOT/'scripts/verify-observed-progress-v358.py');v=importlib.util.module_from_spec(vp);vp.loader.exec_module(v)
from training.future_phrase_v361 import make,HORIZONS

def extended_check(model,info,native,vocab,cases):
 path=n.A/info['archive'];assert n.sha(path)==info['sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));short=json.loads(gzip.decompress((n.A/native['archive']).read_bytes()))['greedy'];byname={x['name']:x for x in short};maximum=bad=same8=ab8=0;pairs=0
 for row in rows:
  ps=[x['on']['pitch'] for x in row['pairs']];assert len(ps)==64 and row['pairs'][:24]==byname[row['name']]['pairs'];assert row['flags']==v.v.v.flags(ps) and row['visible']==v.v.v.checks.independent_visible([x['pitch'] for x in cases[row['name']]['events'][::2]],ps);m=max(len(list(g)) for _,g in n.n.itertools.groupby(ps));maximum=max(maximum,m);bad+=int(m>=24);same8+=int(row['flags']['same8']);ab8+=int(row['flags']['alternating8'])
  for z in row['pairs']:
   a,b=z['on'],z['off'];assert a['inst']==b['inst']==1 and a['pitch']==b['pitch'] and 0<=a['pitch']<128 and a['vel']>0 and b['vel']==0 and a['time']>=0 and b['time']>0;pairs+=1
 assert len(rows)==55 and maximum==info['max_generated_same'] and bad==info['cases24'] and same8==info['Same8'] and ab8==info['AB8'];torch.set_num_threads(1)
 for row in (rows[0],rows[-1],next(x for x in rows if x['name']=='short2-input9-stream17')):assert n.e.attach(n.n.generate(model,cases[row['name']],vocab,'greedy',64),cases[row['name']])==row
 return pairs,192

def main():
 records,vocab,tensors,old_count,*_=n.e.setup();pre=json.loads((n.R/'real-future-v361-preparation.json').read_text());protocol=json.loads((n.R/'real-future-v362-protocol.json').read_text());assert protocol['implementation_sha256']==n.sha(ROOT/'scripts/train-real-future-v362.py') and protocol['model_sha256']==n.sha(ROOT/'training/future_phrase_v361.py');assert protocol['preparation_sha256']==n.sha(n.R/'real-future-v361-preparation.json') and pre['implementation_sha256']==n.sha(ROOT/'scripts/prepare-real-future-v361.py');source=n.n.e.DATA/'positions.json.gz';assert n.sha(source)==pre['source_sha256'];positions=json.loads(gzip.decompress(source.read_bytes()));lookup={(x['group'],x['line'],x['target_index']):x for x in positions};path=n.chain.A/pre['rows_archive'];assert n.sha(path)==pre['rows_sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));links=0;groups={}
 for r in rows:
  orig=positions[r['source_position']];assert (r['group'],r['line'],r['target_index'])==(orig['group'],orig['line'],orig['target_index']);assert len(r['future'])==24;groups[r['group']]=groups.get(r['group'],0)+1
  for j,note in enumerate(r['future']):
   raw=lookup[r['group'],r['line'],r['target_index']+j];assert note==raw['target'];before=orig['input'][-1] if j==0 else r['future'][j-1];assert n.chain.p.identity(raw['input'][-1])==n.chain.p.identity(before);assert 0<=note['pitch']<128;links+=1
 assert len(rows)==pre['positions']==17877 and groups==pre['by_group'] and links==429048;drawpath=n.A/'draws.json.gz';assert n.sha(drawpath)==protocol['draws_sha256'];draws=json.loads(gzip.decompress(drawpath.read_bytes()));original=json.loads((n.R/'solo-expansion-v340-draws.json').read_text());raw=v.v.raw_curves(records);np=json.loads((n.R/'macro-native-v325-protocol.json').read_text());cases={x['name']:x for x in np['cases']};f5cases={x['name']:x for x in n.n.f5_cases()};v.n.A=n.A;prepared={};curvequeries=0;maxerror=0.;reports=[];updates=pairs=regen=extpairs=extregen=decisions=0
 for seed in (17,29):
  d=draws[str(seed)];assert d['main']==[x['expanded'] for x in original[str(seed)][48:648]] and d['extra']==n.n.p.prior.p.extra_draws(records,tensors,seed+8000) and d['queries']==n.future_draws(rows,seed)
  for q in d['queries']:
   assert len({rows[j]['group'] for j in q['rows']})==5
   for j,l in zip(q['rows'],q['lengths']):
    i=old_count+rows[j]['source_position']*6+5;r=records[i];assert r['metadata']['split']=='train' and r['metadata']['domain']=='solo' and r['target']=={**rows[j]['future'][0],'interval_from_previous':r['target']['interval_from_previous']};assert l in (2,4,8,16)
  parent=json.loads((n.R/f'observed-progress-v358-progress-{seed}.json').read_text());assert n.sha(n.R/f'observed-progress-v358-progress-{seed}.json')==protocol['parents'][str(seed)];initial=load_file(str(n.C/f'seed{seed}-initial.safetensors'))
  with tarfile.open(ROOT/'training/research-archives/observed-progress-v358'/parent['archive']) as tf:old=load(tf.extractfile('model.safetensors').read())
  assert all(torch.equal(x,initial[k]) for k,x in old.items());assert all(torch.equal(initial[f'future_pitch.{j}.{part}'],old[f'interval.{part}']) for j in range(4) for part in ('weight','bias'));model=make(vocab,initial);assert n.e.source_scores(model,records,tensors,old_count)==parent['source'];a,b=v.v.verify_curve(model,raw,parent['length_curve'],parent['source']);curvequeries+=a;maxerror=max(maxerror,b);prepared[seed]=(initial,d,parent);print('SOURCE_CHAINS_AND_NEUTRAL_VERIFIED',seed,flush=True)
 index=json.loads((n.R/'real-future-v362-training.json').read_text())
 for item in index['results']:
  r=json.loads((n.R/item['report']).read_text());reports.append(r);assert r['protocol_sha256']==n.sha(n.R/'real-future-v362-protocol.json');path=n.A/r['archive'];assert n.sha(path)==r['archive_sha256']
  with tarfile.open(path) as tf:ib=tf.extractfile('initial.safetensors').read();wb=tf.extractfile('model.safetensors').read();ob=tf.extractfile('optimizer.pt').read()
  assert hashlib.sha256(ib).hexdigest()==r['initial_sha256'] and hashlib.sha256(wb).hexdigest()==r['weights_sha256'] and hashlib.sha256(ob).hexdigest()==r['optimizer_sha256'];initial,d,parent=prepared[r['seed']];n.e.c.t.b.t.role.same_tree(load(ib),initial);model=make(vocab,initial);opt,trace=n.train_run(model,tensors,old_count,d['main'],d['extra'],d['queries'],rows,r['seed'],r['arm'],expected=r);updates+=600;saved=torch.load(io.BytesIO(ob),map_location='cpu',weights_only=True)
  for key in trace:assert saved[key]==r[key]
  assert saved['step']==600 and torch.equal(torch.get_rng_state(),saved['rng']);n.e.c.t.b.t.role.same_tree(model.state_dict(),load(wb));n.e.c.t.b.t.role.same_tree(opt.state_dict(),saved['optimizer']);assert all(abs(z-(b+.25*e+.25*c+(0. if r['arm']=='control' else .25)*f))<3e-6 for z,b,e,c,f in zip(trace['losses'],trace['base_losses'],trace['extra_losses'],trace['current_losses'],trace['future_losses']))
  if r['arm']=='control':assert all(torch.equal(x,initial[k]) for k,x in model.state_dict().items() if k.startswith('future_pitch.'))
  assert n.e.source_scores(model,records,tensors,old_count)==r['source'];assert n.n.p.prior.p.previous.oldtrial.cohorts(model,records,tensors)==r['repeat_confusion'];decisions+=v.v.scalar.independent_confusion(model,records,tensors,r['repeat_confusion']);a,b=v.v.verify_curve(model,raw,r['length_curve'],r['source']);curvequeries+=a;maxerror=max(maxerror,b);assert n.maximum(r['native'])==r['max_generated_same'];assert n.n.gates(r['source'],r['native'],r['F5'],r['length_curve'],dict(cases24=r['exact64']['cases24']),parent,r['max_generated_same'])==r['failures'];a,b=v.native_check(model,r['native'],cases,vocab);pairs+=a;regen+=b;a,b=v.native_check(model,r['F5'],f5cases,vocab,True);pairs+=a;regen+=b;a,b=extended_check(model,r['exact64'],r['native'],vocab,cases);extpairs+=a;extregen+=b;print('VERIFIED',r['label'],flush=True)
 comparisons=[]
 for seed in (17,29):
  a=next(x for x in reports if x['seed']==seed and x['arm']=='control');b=next(x for x in reports if x['seed']==seed and x['arm']=='future');assert a['input_tokens']==b['input_tokens'];comparisons.append(dict(seed=seed,future_vs_control=n.e.compare(b['source'],b['native'],a['source'],a['native']),per_step_rng_end_states_equal=a['rng_sha256']==b['rng_sha256']))
 assert comparisons==index['comparisons'] and updates==2400 and pairs==17568 and regen==1056 and extpairs==14080 and extregen==768 and curvequeries==169632
 n.write(n.R/'real-future-v362-verification.json',dict(complete=True,actual_candidate_updates=2400,independent_cross_process_replay_updates=updates,losses_tokens_rng_final_weights_optimizer_exact=True,all_initial_final_optimizer_archives_verified=4,real_source_future_links_verified=links,source_future_positions=len(rows),all_auxiliary_draws_TRAIN_only_and_group_balanced=True,neutral_current_inference_core_verified=True,control_future_heads_unchanged=True,independent_raw_curve_queries=curvequeries,max_curve_NLL_delta=maxerror,independent_scalar_repeat_decisions=decisions,native_F5_pairs_checked=pairs,selected_native_pairs_regenerated_exact=regen,exact64_pairs_checked=extpairs,selected_exact64_pairs_regenerated_exact=extregen,other_pairs_not_independently_regenerated=True,installed=False,musicality_verified=False))
if __name__=='__main__':main()
