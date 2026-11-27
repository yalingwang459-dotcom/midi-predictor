"""Independent source-based feedback reconstruction and full training/native replay."""
import gzip,hashlib,importlib.util,io,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load,load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('trial',ROOT/'scripts/train-feedback-v348.py');n=importlib.util.module_from_spec(sp);sp.loader.exec_module(n)
vp=importlib.util.spec_from_file_location('nativechecks',ROOT/'scripts/verify-preserve-before-adapt-v343.py');v=importlib.util.module_from_spec(vp);vp.loader.exec_module(v)
cp=importlib.util.spec_from_file_location('scalar',ROOT/'scripts/verify-correct-teacher-v346.py');scalar=importlib.util.module_from_spec(cp);cp.loader.exec_module(scalar)
from training.pitch_feedback_v347 import generated_history
from training.macro_note_model_v324 import note_arrays
from training.relative_note_model_v329 import logits

def slow_history(model,records,tensors,ids):
 model.eval();torch.set_num_threads(1);expected={k:[] for k in ('pitch','interval','numeric','lengths')}
 with torch.inference_mode():
  for i in ids:
   original=records[i]['input']['notes'];notes=[dict(x) for x in original[:-3]]
   for future in original[-3:]:
    pitch,interval,numeric,length=note_arrays(notes);features=dict(pitch=pitch[None],interval=interval[None],numeric=numeric[None],lengths=torch.tensor([length]));z=int(logits(model,features,[0])[1].argmax(-1));notes.append(dict(future,pitch=z))
   pitch,interval,numeric,length=note_arrays(notes)
   for key,z in [('pitch',pitch),('interval',interval),('numeric',numeric),('lengths',torch.tensor(length))]:expected[key].append(z)
 fast,_=generated_history(model,tensors,ids)
 for k,values in expected.items():assert torch.equal(torch.stack(values),fast[k]),k
 return len(ids)*3

def main():
 records,vocab,tensors,old_count,*_=n.e.setup();pre=json.loads((n.R/'feedback-v347-preparation.json').read_text());pp=json.loads((n.R/'feedback-v347-protocol.json').read_text());protocol=json.loads((n.R/'feedback-v348-protocol.json').read_text());assert pre['protocol_sha256']==n.p.sha(n.R/'feedback-v347-protocol.json') and protocol['preparation_sha256']==n.p.sha(n.R/'feedback-v347-preparation.json');assert pp['implementation_sha256']==n.p.sha(ROOT/'scripts/prepare-feedback-v347.py');assert protocol['implementation_sha256']==n.p.sha(ROOT/'scripts/train-feedback-v348.py');assert pp['helper_sha256']==protocol['helper_sha256']==n.p.sha(ROOT/'training/pitch_feedback_v347.py');assert protocol['confusion_sha256']==n.p.sha(ROOT/'scripts/audit-repeat-decisions-v344.py');assert pp['vocabulary_sha256']==n.p.sha(n.e.DATA/'train-vocabulary.json');assert pp['base_draws_sha256']==n.p.sha(n.R/'solo-expansion-v340-draws.json')
 draws=json.loads((n.R/'solo-expansion-v340-draws.json').read_text());np=json.loads((n.R/'macro-native-v325-protocol.json').read_text());cases={x['name']:x for x in np['cases']};f5cases={x['name']:x for x in v.f5.cases()};pairs=regen=updates=decisions=feedback_notes=0;prepared={}
 for seed in (17,29):
  base=pre['seeds'][str(seed)];path=n.p.A/base['extra_archive'];assert n.p.sha(path)==base['extra_sha256'];extra=json.loads(gzip.decompress(path.read_bytes()));assert extra==n.p.extra_draws(records,seed) and len(extra)==600
  for row in extra:
   assert len(row)==18
   for i in row:assert records[i]['metadata']['split']=='train' and int(tensors['lengths'][i])>3
   for d in ('old','new','solo'):
    for l in (4,8,16):assert sum(records[i]['metadata']['domain']==d and records[i]['metadata']['requested_length']==l for i in row)==2
  model,parent=n.p.initial(seed,vocab);assert pp['parents'][str(seed)]==n.p.sha(n.R/f'canonical-wide-v338-seed{seed}.json');old=json.loads((n.R/f'solo-expansion-v340-expanded-{seed}.json').read_text());assert old['initial_sha256']==base['initial_sha256'];initial=load_file(str(n.p.C/f'seed{seed}-initial.safetensors'));n.e.c.t.b.t.role.same_tree(model.state_dict(),initial)
  assert n.e.source_scores(model,records,tensors,old_count)==base['baseline_source']==old['baseline_source']
  for domain in ('old','new'):
   fit=base['baseline_source']['old_TRAIN'][domain];assert fit['repeat_exit']['correct']/fit['repeat_exit']['n']>=.7 and fit['repeat_continue']['correct']/fit['repeat_continue']['n']>=.9
  ids=[i for row in extra[:12] for i in row];assert n.p.audit(model,records,tensors,ids)==base['feedback_audit'];feedback_notes+=slow_history(model,records,tensors,ids)
  v.s.A=n.p.A;a,b=v.native_check(model,base['baseline_native'],cases,vocab);pairs+=a;regen+=b;a,b=v.native_check(model,base['baseline_F5'],f5cases,vocab,True);pairs+=a;regen+=b
  mainb=[x['expanded'] for x in draws[str(seed)][:600]];unique={records[i]['metadata']['source_row'] for row in mainb+extra for i in row if records[i]['metadata']['domain']=='solo'};assert len(unique)==base['unique_solo_positions_in_main_and_extra'];prepared[seed]=(initial,extra,mainb);print('BASELINE_VERIFIED',seed,flush=True)
 data=json.loads((n.R/'feedback-v348-training.json').read_text());reports=[]
 for item in data['results']:
  r=json.loads((n.R/item['report']).read_text());reports.append(r);assert r['protocol_sha256']==n.p.sha(n.R/'feedback-v348-protocol.json');path=n.A/r['archive'];assert n.p.sha(path)==r['archive_sha256']
  with tarfile.open(path) as tf:ib=tf.extractfile('initial.safetensors').read();wb=tf.extractfile('model.safetensors').read();ob=tf.extractfile('optimizer.pt').read()
  assert hashlib.sha256(ib).hexdigest()==r['initial_sha256']==pre['seeds'][str(r['seed'])]['initial_sha256'];assert hashlib.sha256(wb).hexdigest()==r['weights_sha256'] and hashlib.sha256(ob).hexdigest()==r['optimizer_sha256'];initial,extra,mainb=prepared[r['seed']];n.e.c.t.b.t.role.same_tree(load(ib),initial);model=n.t.make(vocab,initial)
  opt,trace=n.train_run(model,tensors,mainb,extra,r['seed'],r['arm'],expected=r);updates+=600;saved=torch.load(io.BytesIO(ob),map_location='cpu',weights_only=True)
  assert saved['step']==600 and torch.equal(torch.get_rng_state(),saved['rng']);n.e.c.t.b.t.role.same_tree(opt.state_dict(),saved['optimizer']);n.e.c.t.b.t.role.same_tree(model.state_dict(),load(wb))
  for key in trace:assert trace[key]==r[key]==saved[key]
  assert torch.equal(model.pitch.weight,initial['pitch.weight']) and torch.equal(model.pitch.bias,initial['pitch.bias']);assert n.e.source_scores(model,records,tensors,old_count)==r['source'];assert n.cohorts(model,records,tensors)==r['repeat_confusion'];decisions+=scalar.independent_confusion(model,records,tensors,r['repeat_confusion']);assert n.gates(r['source'],r['native'],r['F5'],pre['seeds'][str(r['seed'])])==r['failures'] and (not r['failures'])==r['passes_local_gates']
  feedback_notes+=slow_history(model,records,tensors,extra[0]);v.s.A=n.A;a,b=v.native_check(model,r['native'],cases,vocab);pairs+=a;regen+=b;a,b=v.native_check(model,r['F5'],f5cases,vocab,True);pairs+=a;regen+=b;print('VERIFIED',r['label'],flush=True)
 comparisons=[]
 for seed in (17,29):
  a=next(x for x in reports if x['seed']==seed and x['arm']=='source');b=next(x for x in reports if x['seed']==seed and x['arm']=='feedback');comparisons.append(dict(seed=seed,feedback_vs_source=n.e.compare(b['source'],b['native'],a['source'],a['native'])))
 assert comparisons==data['comparisons'] and updates==2400 and pairs==26352 and regen==1440 and feedback_notes==1512
 n.p.write(n.R/'feedback-v348-verification.json',dict(complete=True,actual_candidate_updates=2400,independent_cross_process_replay_updates=updates,losses_feedback_counts_final_weights_optimizer_RNG_exact=True,all_initial_final_optimizer_archives_verified=4,all_extra_draws_rebuilt_and_TRAIN_only=True,baseline_train_exit_and_continuation_fit_preserved=True,source_scores_and_gates_recomputed=True,independent_scalar_repeat_decisions=decisions,feedback_pitch_steps_independently_rebuilt_from_notes=feedback_notes,hidden_suffix_and_target_invariance_verified=True,native_F5_pairs_checked=pairs,selected_pairs_regenerated_exact=regen,other_pairs_not_independently_regenerated=True,installed=False,musicality_verified=False))
if __name__=='__main__':main()
