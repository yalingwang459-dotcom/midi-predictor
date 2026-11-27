"""Full independent replay and source-note verification for retained-base length additions."""
import gzip,hashlib,importlib.util,io,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load,load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('trial',ROOT/'scripts/train-added-lengths-v354.py');n=importlib.util.module_from_spec(sp);sp.loader.exec_module(n)
vp=importlib.util.spec_from_file_location('checks',ROOT/'scripts/verify-lengths-v351.py');v=importlib.util.module_from_spec(vp);vp.loader.exec_module(v)
from training.authentic_lengths_v350 import crop
from training.macro_note_model_v324 import note_arrays

def main():
 records,vocab,tensors,old_count,*_=n.e.setup();raw=v.raw_curves(records);pre=json.loads((n.R/'added-lengths-v353-preparation.json').read_text());pp=json.loads((n.R/'added-lengths-v353-protocol.json').read_text());protocol=json.loads((n.R/'added-lengths-v354-protocol.json').read_text());base=json.loads((n.R/'feedback-v347-preparation.json').read_text());curvebase=json.loads((n.R/'authentic-lengths-v350-preparation.json').read_text());draws=json.loads((n.R/'solo-expansion-v340-draws.json').read_text())
 assert pre['protocol_sha256']==n.p.sha(n.R/'added-lengths-v353-protocol.json') and protocol['preparation_sha256']==n.p.sha(n.R/'added-lengths-v353-preparation.json');assert pp['implementation_sha256']==n.p.sha(ROOT/'scripts/prepare-added-lengths-v353.py') and protocol['implementation_sha256']==n.p.sha(ROOT/'scripts/train-added-lengths-v354.py');assert pp['crop_helper_sha256']==n.p.sha(ROOT/'training/authentic_lengths_v350.py');assert pp['draws_sha256']==n.p.sha(n.R/'solo-expansion-v340-draws.json');assert pp['baseline_sha256']==protocol['baseline_report_sha256']==n.p.sha(n.R/'feedback-v347-preparation.json');assert pp['curve_baseline_sha256']==protocol['baseline_curve_sha256']==n.p.sha(n.R/'authentic-lengths-v350-preparation.json');assert protocol['inherited_gate_sha256']==n.p.sha(ROOT/'scripts/train-lengths-v351.py')
 np=json.loads((n.R/'macro-native-v325-protocol.json').read_text());cases={x['name']:x for x in np['cases']};f5cases={x['name']:x for x in v.v.f5.cases()};prepared={};pairs=regen=updates=decisions=queries=reencoded=0;maxerror=0.
 for seed in (17,29):
  prep=pre['seeds'][str(seed)];path=n.p.A/prep['extra_archive'];assert n.p.sha(path)==prep['extra_sha256'];extra=json.loads(gzip.decompress(path.read_bytes()));assert extra==n.p.extra_draws(records,tensors,seed) and len(extra)==600;mainb=[x['expanded'] for x in draws[str(seed)][:600]]
  assert sum(len(row) for row in mainb)==prep['main_source_target_instances']==43200;assert sum(int(tensors['lengths'][row].sum()) for row in mainb)==prep['main_input_note_tokens']
  for ids,row in zip(mainb,extra):
   assert all(records[i]['metadata']['split']=='train' for i in ids) and len(row['ids'])==18 and sum(row['lengths'])==144
   assert sorted(row['lengths'])==sorted(list(n.p.previous.SPARSE)+[5]*6+[6]*2)
   for domain in ('old','new','solo'):assert sum(records[i]['metadata']['domain']==domain for i in row['ids'])==6
   for requested in ([8]*18,row['lengths']):
    actual=crop(tensors,row['ids'],requested);assert int(actual['lengths'].sum())==144
    for j,(i,l) in enumerate(zip(row['ids'],requested)):
     r=records[i];assert r['metadata']['split']=='train' and r['metadata']['requested_length']==16 and len(r['input']['notes'])==16;notes=r['input']['notes'][-l:];a,b,c,length=note_arrays(notes);assert torch.equal(a,actual['pitch'][j]) and torch.equal(b,actual['interval'][j]) and torch.equal(c,actual['numeric'][j]) and int(actual['lengths'][j])==length;assert int(tensors['y'][i,0])==r['target']['pitch'] and int(tensors['y'][i,3])==r['target']['pitch']-notes[-1]['pitch']+127;reencoded+=1
  initial=load_file(str(n.p.C/f'seed{seed}-initial.safetensors'));assert n.p.sha(n.p.C/f'seed{seed}-initial.safetensors')==prep['initial_sha256']==base['seeds'][str(seed)]['initial_sha256'];model,parent=n.p.p.p.initial(seed,vocab);n.e.c.t.b.t.role.same_tree(model.state_dict(),initial);assert n.e.source_scores(model,records,tensors,old_count)==base['seeds'][str(seed)]['baseline_source'];a,b=v.verify_curve(model,raw,curvebase['seeds'][str(seed)]['baseline_curve'],base['seeds'][str(seed)]['baseline_source']);queries+=a;maxerror=max(maxerror,b);v.v.s.A=n.p.p.p.A;a,b=v.v.native_check(model,base['seeds'][str(seed)]['baseline_native'],cases,vocab);pairs+=a;regen+=b;a,b=v.v.native_check(model,base['seeds'][str(seed)]['baseline_F5'],f5cases,vocab,True);pairs+=a;regen+=b;prepared[seed]=(initial,mainb,extra);print('BASELINE_AND_ALL_EXTRA_VIEWS_VERIFIED',seed,flush=True)
 data=json.loads((n.R/'added-lengths-v354-training.json').read_text());reports=[]
 for item in data['results']:
  r=json.loads((n.R/item['report']).read_text());reports.append(r);assert r['protocol_sha256']==n.p.sha(n.R/'added-lengths-v354-protocol.json');path=n.A/r['archive'];assert n.p.sha(path)==r['archive_sha256']
  with tarfile.open(path) as tf:ib=tf.extractfile('initial.safetensors').read();wb=tf.extractfile('model.safetensors').read();ob=tf.extractfile('optimizer.pt').read()
  assert hashlib.sha256(ib).hexdigest()==r['initial_sha256']==pre['seeds'][str(r['seed'])]['initial_sha256'];assert hashlib.sha256(wb).hexdigest()==r['weights_sha256'] and hashlib.sha256(ob).hexdigest()==r['optimizer_sha256'];initial,mainb,extra=prepared[r['seed']];n.e.c.t.b.t.role.same_tree(initial,load(ib));model=n.t.make(vocab,initial);opt,trace=n.train_run(model,tensors,mainb,extra,r['seed'],r['arm'],expected=r);updates+=600;saved=torch.load(io.BytesIO(ob),map_location='cpu',weights_only=True)
  for key in trace:assert saved[key]==r[key]
  assert all(abs(z-(b+.25*x))<=2e-6 for z,b,x in zip(trace['losses'],trace['base_losses'],trace['extra_losses']))
  assert trace['main_tokens']==[int(tensors['lengths'][ids].sum()) for ids in mainb] and trace['extra_tokens']==[144]*600
  assert saved['step']==600 and torch.equal(torch.get_rng_state(),saved['rng']);n.e.c.t.b.t.role.same_tree(opt.state_dict(),saved['optimizer']);n.e.c.t.b.t.role.same_tree(model.state_dict(),load(wb));assert torch.equal(model.pitch.weight,initial['pitch.weight']) and torch.equal(model.pitch.bias,initial['pitch.bias']);assert n.e.source_scores(model,records,tensors,old_count)==r['source'];assert n.p.previous.oldtrial.cohorts(model,records,tensors)==r['repeat_confusion'];decisions+=v.scalar.independent_confusion(model,records,tensors,r['repeat_confusion']);a,b=v.verify_curve(model,raw,r['length_curve'],r['source']);queries+=a;maxerror=max(maxerror,b)
  maximum=n.generated_max(r['native']);assert maximum==r['max_generated_same'];fail=n.gates(r['source'],r['native'],r['F5'],r['length_curve'],base['seeds'][str(r['seed'])],curvebase['seeds'][str(r['seed'])]['baseline_curve'],maximum);assert fail==r['failures'] and (not fail)==r['passes_local_gates'];v.v.s.A=n.A;a,b=v.v.native_check(model,r['native'],cases,vocab);pairs+=a;regen+=b;a,b=v.v.native_check(model,r['F5'],f5cases,vocab,True);pairs+=a;regen+=b;print('VERIFIED',r['label'],flush=True)
 comparisons=[]
 for seed in (17,29):
  a=next(x for x in reports if x['seed']==seed and x['arm']=='eight');b=next(x for x in reports if x['seed']==seed and x['arm']=='sparse');assert a['main_tokens']==b['main_tokens'] and a['extra_tokens']==b['extra_tokens'] and all(x==144 for x in a['extra_tokens']);comparisons.append(dict(seed=seed,sparse_vs_eight=n.e.compare(b['source'],b['native'],a['source'],a['native']),sparse_curve_vs_eight=n.p.previous.curve_comparison(b['length_curve'],a['length_curve']),per_step_rng_end_states_equal=a['rng_sha256']==b['rng_sha256']))
 assert comparisons==data['comparisons'] and updates==2400 and pairs==26352 and regen==1440 and queries==169632 and reencoded==43200
 n.p.write(n.R/'added-lengths-v354-verification.json',dict(complete=True,actual_candidate_updates=2400,independent_cross_process_replay_updates=updates,losses_main_extra_tokens_rng_final_weights_optimizer_exact=True,all_initial_final_optimizer_archives_verified=4,all_added_contexts_reencoded_from_source_notes=reencoded,original_main_fullweight_and_views_preserved=True,all_draws_TRAIN_only_and_exactly_rebuilt=True,independent_raw_curve_queries=queries,max_raw_curve_NLL_delta=maxerror,source_and_gates_recomputed=True,independent_scalar_repeat_decisions=decisions,native_F5_pairs_checked=pairs,selected_pairs_regenerated_exact=regen,other_pairs_not_independently_regenerated=True,installed=False,musicality_verified=False))
if __name__=='__main__':main()
