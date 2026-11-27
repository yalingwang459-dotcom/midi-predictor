"""Independent raw-note contexts, budget accounting, curves and full optimization replay."""
import gzip,hashlib,importlib.util,io,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load,load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('trial',ROOT/'scripts/train-lengths-v351.py');n=importlib.util.module_from_spec(sp);sp.loader.exec_module(n)
vp=importlib.util.spec_from_file_location('nativechecks',ROOT/'scripts/verify-preserve-before-adapt-v343.py');v=importlib.util.module_from_spec(vp);vp.loader.exec_module(v)
cp=importlib.util.spec_from_file_location('scalar',ROOT/'scripts/verify-correct-teacher-v346.py');scalar=importlib.util.module_from_spec(cp);cp.loader.exec_module(scalar)
from training.authentic_lengths_v350 import crop,full_indices,KEYS
from training.macro_note_model_v324 import note_arrays
from training.relative_note_model_v329 import logits

def raw_curves(records):
 out={}
 for domain in ('old','new'):
  rows=[r for r in records if r['metadata']['domain']==domain and r['metadata']['split']=='development' and r['metadata']['requested_length']==16];out[domain]={}
  for length in range(1,17):
   data={k:[] for k in KEYS};ys=[]
   for r in rows:
    a,b,c,l=note_arrays(r['input']['notes'][-length:])
    for k,z in [('pitch',a),('interval',b),('numeric',c),('lengths',torch.tensor(l))]:data[k].append(z)
    ys.append(r['target']['pitch'])
   out[domain][str(length)]=({k:torch.stack(z) for k,z in data.items()},torch.tensor(ys))
 return out

def verify_curve(model,raw,expected,source):
 model.eval();torch.set_num_threads(4);error=0.;queries=0
 with torch.inference_mode():
  for domain,views in raw.items():
   for length,(features,y) in views.items():
    correct=0;total_nll=0.
    for start in range(0,len(y),97):
     ids=list(range(start,min(start+97,len(y))));z=logits(model,features,ids)[1];correct+=int((z.argmax(-1)==y[ids]).sum());total_nll+=float(torch.nn.functional.cross_entropy(z,y[ids],reduction='sum'));queries+=len(ids)
    r=expected[domain][length];delta=abs(total_nll/len(y)-r['pitch_nll']);error=max(error,delta);assert r['n']==len(y) and r['correct']==correct and delta<=2e-5
    if length in ('1','2','16'):assert source['development'][domain][length]['correct']==correct and abs(source['development'][domain][length]['pitch_nll']-r['pitch_nll'])<=2e-5
 return queries,error

def main():
 records,vocab,tensors,old_count,*_=n.e.setup();full=full_indices(records);raw=raw_curves(records);pre=json.loads((n.R/'authentic-lengths-v350-preparation.json').read_text());pp=json.loads((n.R/'authentic-lengths-v350-protocol.json').read_text());protocol=json.loads((n.R/'authentic-lengths-v351-protocol.json').read_text());oldpre=json.loads((n.R/'feedback-v347-preparation.json').read_text())
 for filename,key in [('scripts/prepare-lengths-v350.py','implementation_sha256'),('training/authentic_lengths_v350.py','helper_sha256')]:assert pp[key]==n.p.sha(ROOT/filename)
 assert protocol['implementation_sha256']==n.p.sha(ROOT/'scripts/train-lengths-v351.py');assert protocol['legacy_gate_sha256']==n.p.sha(ROOT/'scripts/train-feedback-v348.py');assert protocol['helper_sha256']==pp['helper_sha256'];assert pre['protocol_sha256']==n.p.sha(n.R/'authentic-lengths-v350-protocol.json') and protocol['preparation_sha256']==n.p.sha(n.R/'authentic-lengths-v350-preparation.json');assert pp['draws_sha256']==n.p.sha(n.R/'solo-expansion-v340-draws.json');assert pp['vocabulary_sha256']==n.p.sha(n.e.DATA/'train-vocabulary.json');assert protocol['baseline_report_sha256']==n.p.sha(n.R/'feedback-v347-preparation.json')
 draws=json.loads((n.R/'solo-expansion-v340-draws.json').read_text());np=json.loads((n.R/'macro-native-v325-protocol.json').read_text());cases={x['name']:x for x in np['cases']};f5cases={x['name']:x for x in v.f5.cases()};pairs=regen=updates=decisions=curvequeries=views=0;maxerror=0.;prepared={}
 for seed in (17,29):
  prep=pre['seeds'][str(seed)];base=oldpre['seeds'][str(seed)];path=n.p.A/prep['lengths_archive'];assert n.p.sha(path)==prep['lengths_sha256'];lengths=json.loads(gzip.decompress(path.read_bytes()));mainb=[x['expanded'] for x in draws[str(seed)][:600]];assert lengths==n.p.batches(records,tensors,full,mainb,seed);assert n.p.check_crops(records,tensors,full,mainb,lengths)==prep['checks']
  for ids,new in zip(mainb,lengths):
   raw_source=sum(len(records[i]['input']['notes']) for i in ids);actual=sum(min(l,len(records[full[i]]['input']['notes'])) for i,l in zip(ids,new));assert raw_source==actual
   assert all(records[i]['metadata']['split']=='train' for i in ids)
   for j,i in enumerate(ids):
    assert 1<=new[j]<=len(records[full[i]]['input']['notes']);assert records[full[i]]['target']==records[i]['target'];views+=1
  initial=load_file(str(n.p.C/f'seed{seed}-initial.safetensors'));assert n.p.sha(n.p.C/f'seed{seed}-initial.safetensors')==prep['initial_sha256']==base['initial_sha256'];model,parent=n.p.p.initial(seed,vocab);n.e.c.t.b.t.role.same_tree(model.state_dict(),initial);assert n.p.sha(n.R/f'canonical-wide-v338-seed{seed}.json')==pp['parents'][str(seed)]
  source=n.e.source_scores(model,records,tensors,old_count);assert source==base['baseline_source'];a,b=verify_curve(model,raw,prep['baseline_curve'],source);curvequeries+=a;maxerror=max(maxerror,b)
  v.s.A=n.p.p.A;a,b=v.native_check(model,base['baseline_native'],cases,vocab);pairs+=a;regen+=b;a,b=v.native_check(model,base['baseline_F5'],f5cases,vocab,True);pairs+=a;regen+=b;prepared[seed]=(initial,mainb,lengths);print('BASELINE_VERIFIED',seed,flush=True)
 reports=[];data=json.loads((n.R/'authentic-lengths-v351-training.json').read_text())
 for item in data['results']:
  r=json.loads((n.R/item['report']).read_text());reports.append(r);assert r['protocol_sha256']==n.p.sha(n.R/'authentic-lengths-v351-protocol.json');path=n.A/r['archive'];assert n.p.sha(path)==r['archive_sha256']
  with tarfile.open(path) as tf:ib=tf.extractfile('initial.safetensors').read();wb=tf.extractfile('model.safetensors').read();ob=tf.extractfile('optimizer.pt').read()
  assert hashlib.sha256(ib).hexdigest()==r['initial_sha256']==pre['seeds'][str(r['seed'])]['initial_sha256'];assert hashlib.sha256(wb).hexdigest()==r['weights_sha256'] and hashlib.sha256(ob).hexdigest()==r['optimizer_sha256'];initial,mainb,lengths=prepared[r['seed']];n.e.c.t.b.t.role.same_tree(initial,load(ib));model=n.t.make(vocab,initial);opt,trace=n.train_run(model,records,tensors,full,mainb,lengths,r['seed'],r['arm'],expected=r);updates+=600;saved=torch.load(io.BytesIO(ob),map_location='cpu',weights_only=True)
  for key in trace:assert saved[key]==r[key]
  assert saved['step']==600 and torch.equal(torch.get_rng_state(),saved['rng']);n.e.c.t.b.t.role.same_tree(opt.state_dict(),saved['optimizer']);n.e.c.t.b.t.role.same_tree(model.state_dict(),load(wb));assert torch.equal(model.pitch.weight,initial['pitch.weight']) and torch.equal(model.pitch.bias,initial['pitch.bias']);assert n.e.source_scores(model,records,tensors,old_count)==r['source'];assert n.oldtrial.cohorts(model,records,tensors)==r['repeat_confusion'];decisions+=scalar.independent_confusion(model,records,tensors,r['repeat_confusion']);a,b=verify_curve(model,raw,r['length_curve'],r['source']);curvequeries+=a;maxerror=max(maxerror,b)
  fail=n.gates(r['source'],r['native'],r['F5'],r['length_curve'],oldpre['seeds'][str(r['seed'])],pre['seeds'][str(r['seed'])]['baseline_curve']);assert fail==r['failures'] and (not fail)==r['passes_local_gates'];v.s.A=n.A;a,b=v.native_check(model,r['native'],cases,vocab);pairs+=a;regen+=b;a,b=v.native_check(model,r['F5'],f5cases,vocab,True);pairs+=a;regen+=b;print('VERIFIED',r['label'],flush=True)
 comparisons=[]
 for seed in (17,29):
  a=next(x for x in reports if x['seed']==seed and x['arm']=='six');b=next(x for x in reports if x['seed']==seed and x['arm']=='broad');assert a['input_tokens']==b['input_tokens'];comparisons.append(dict(seed=seed,broad_vs_six=n.e.compare(b['source'],b['native'],a['source'],a['native']),sparse_curve_broad_vs_six=n.curve_comparison(b['length_curve'],a['length_curve']),all_per_step_rng_end_states_equal=a['rng_sha256']==b['rng_sha256']))
 assert comparisons==data['comparisons'] and updates==2400 and pairs==26352 and regen==1440 and curvequeries==169632 and views==86400
 n.p.write(n.R/'authentic-lengths-v351-verification.json',dict(complete=True,actual_candidate_updates=2400,independent_cross_process_replay_updates=updates,losses_tokens_rng_hash_final_weights_optimizer_exact=True,all_initial_final_optimizer_archives_verified=4,all_TRAIN_draws_length_masks_and_exact_token_budgets_verified=True,matched_source_target_instances_checked=views,independent_raw_note_curve_queries=curvequeries,max_raw_curve_NLL_delta=maxerror,source_and_gates_recomputed=True,independent_scalar_repeat_decisions=decisions,native_F5_pairs_checked=pairs,selected_pairs_regenerated_exact=regen,other_pairs_not_independently_regenerated=True,installed=False,musicality_verified=False))
if __name__=='__main__':main()
