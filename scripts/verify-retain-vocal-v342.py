"""Independent full training replay and causal teacher/retention verification."""
import gzip,hashlib,importlib.util,io,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load,load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('trial',ROOT/'scripts/train-retain-vocal-v342.py');t=importlib.util.module_from_spec(sp);sp.loader.exec_module(t)
vp=importlib.util.spec_from_file_location('checks',ROOT/'scripts/verify-solo-expansion-v340.py');checks=importlib.util.module_from_spec(vp);vp.loader.exec_module(checks)
fp=importlib.util.spec_from_file_location('F5',ROOT/'scripts/audit-f5-visible-v341.py');f5=importlib.util.module_from_spec(fp);fp.loader.exec_module(f5)
from training.relative_note_model_v329 import logits
from training.studio_task_learning import flags
from training.macro_note_model_v324 import load_data


def inspect(model,info,cases,vocab,F5=False):
 path=t.A/info['archive'];assert t.e.c.t.b.t.role.sha(path)==info['sha256'];data=json.loads(gzip.decompress(path.read_bytes()));summaries={} if F5 else [];pairs=regenerated=0
 for policy,rows in data.items():
  assert len(rows)==((12 if policy=='sample' else 6) if F5 else (110 if policy=='sample' else 55))
  for r in rows:
   p=[n['on']['pitch'] for n in r['pairs']];prefix=[n['pitch'] for n in cases[r['name']]['events'][::2]];assert r['flags']==flags(p) and r['visible']==checks.independent_visible(prefix,p) and len(p)==24
   for pair in r['pairs']:
    a,b=pair['on'],pair['off'];assert a['inst']==b['inst']==1 and a['pitch']==b['pitch'] and 0<=a['pitch']<128 and 0<a['vel']<=127 and b['vel']==0 and a['time']>=0 and b['time']>0;pairs+=1
  if F5:
   summaries[policy]=dict(n=len(rows),generated_same8=sum(r['flags']['same8'] for r in rows),visible_same8=sum(r['visible']['same8_touching_generated'] for r in rows),visible_same24=sum(r['visible']['same24_touching_generated'] for r in rows),max_visible_same=max(r['visible']['longest_same_run_touching_generated'] for r in rows))
  else:
   for suite in ('primary80','short30'):
    rr=[r for r in rows if r['suite']==suite];summaries.append(dict(policy=policy,suite=suite,n=len(rr),flags={k:sum(r['flags'][k] for r in rr) for k in ('same4','same8','alternating8')},visible={k:sum(r['visible'][k] for r in rr) for k in ('same8_touching_generated','same24_touching_generated','alternating8_touching_generated')},max_visible_same=max(r['visible']['longest_same_run_touching_generated'] for r in rr)))
  torch.set_num_threads(1)
  selected=[0,len(rows)//2,len(rows)-1] if not F5 else [0,len(rows)-1]
  for idx in selected:
   r=rows[idx];assert t.e.attach(t.e.c.t.b.t.generate(model,cases[r['name']],vocab,policy),cases[r['name']])==r;regenerated+=24
 assert summaries==info['summaries'];return pairs,regenerated


def full_KL(model,tensors,teacher):
 total=0.;model.eval();torch.set_num_threads(4)
 with torch.inference_mode():
  for start in range(0,len(teacher['ids']),256):
   ids=teacher['ids'][start:start+256].tolist();p=logits(model,tensors,ids)[1].log_softmax(-1);q=teacher['logprob'][start:start+len(ids)]
   total+=float(torch.nn.functional.kl_div(p,q,log_target=True,reduction='sum'))
 return total/len(teacher['ids'])


def main():
 records,vocab,tensors,old_count,positions,lookup=t.e.setup();p=json.loads((t.R/'retain-vocal-v342-protocol.json').read_text());assert t.e.c.t.b.t.role.sha(ROOT/'scripts/train-retain-vocal-v342.py')==p['implementation_sha256'] and t.e.c.t.b.t.role.sha(ROOT/'scripts/train-solo-expansion-v340.py')==p['source_implementation_sha256']
 _,_,old=load_data(ROOT);assert all(torch.equal(old[key],tensors[key][:old_count]) for key in ('pitch','interval','numeric','lengths'));del old
 dp=t.R/'solo-expansion-v340-draws.json';assert t.e.c.t.b.t.role.sha(dp)==p['draws_sha256'];draws=json.loads(dp.read_text())
 ids=[i for i,r in enumerate(records[:old_count]) if r['metadata']['split']=='train' and r['metadata']['domain']=='old' and r['metadata']['requested_length'] in (4,8,16) and r['metadata']['source_fullhistory_kind']!='repeat_exit'];assert len(ids)==13803
 teacher_index=torch.full((len(records),),-1,dtype=torch.long);teacher_index[ids]=torch.arange(len(ids));teachers={};teacher_reference={}
 for seed in (17,29):
  cachepath=t.A/f'teacher{seed}.safetensors';assert t.e.c.t.b.t.role.sha(cachepath)==p['teachers'][str(seed)]['cache_sha256'];cache=load_file(str(cachepath));assert cache['ids'].tolist()==ids
  model,digest=t.teacher_model(seed);assert digest==p['teachers'][str(seed)]['teacher_archive_sha256'];model.eval();rows=[];torch.set_num_threads(4)
  with torch.inference_mode():
   for start in range(0,len(ids),256):rows.append(logits(model,tensors,ids[start:start+256])[1].log_softmax(-1))
  live=torch.cat(rows);assert float((live-cache['logprob']).abs().max())<=2e-5 and torch.isfinite(live).all()
  assert torch.allclose(cache['logprob'].logsumexp(-1),torch.zeros(len(ids)),atol=2e-6,rtol=0)
  chosen=ids[:12];altered=dict(tensors);altered['y']=tensors['y'].clone();altered['y'][:,:]=0
  with torch.inference_mode():assert torch.equal(logits(model,tensors,chosen)[1],logits(model,altered,chosen)[1])
  # DEV teacher scores are measured only for interpretation after training, not anchors.
  teacher_reference[str(seed)]=t.e.c.t.b.t.source_score(model,records[:old_count],tensors)['old']['16']['cohorts']['repeat_continue']
  teachers[seed]=cache
 nativep=json.loads((t.R/'macro-native-v325-protocol.json').read_text());cases={r['name']:r for r in nativep['cases']};f5cases={r['name']:r for r in f5.cases()};assert list(f5cases.values())==json.loads((t.R/'F5-visible-v341-protocol.json').read_text())['cases']
 index=json.loads((t.R/'retain-vocal-v342-training.json').read_text());results=[];reports=[];updates=pairs=regenerated=0
 for item in index['results']:
  r=json.loads((t.R/item['report']).read_text());reports.append(r);assert r['protocol_sha256']==t.e.c.t.b.t.role.sha(t.R/'retain-vocal-v342-protocol.json')
  parentp=t.R/f"solo-expansion-v340-expanded-{r['seed']}.json";assert t.e.c.t.b.t.role.sha(parentp)==p['parents'][str(r['seed'])];parent=json.loads(parentp.read_text())
  with tarfile.open(t.e.A/parent['archive']) as tar:parentstate=load(tar.extractfile('model.safetensors').read())
  archive=t.A/r['archive'];assert t.e.c.t.b.t.role.sha(archive)==r['archive_sha256']
  with tarfile.open(archive) as tar:ib=tar.extractfile('initial.safetensors').read();wb=tar.extractfile('model.safetensors').read();ob=tar.extractfile('optimizer.pt').read()
  assert hashlib.sha256(ib).hexdigest()==r['initial_sha256'] and hashlib.sha256(wb).hexdigest()==r['weights_sha256'] and hashlib.sha256(ob).hexdigest()==r['optimizer_sha256']
  initial=load(ib);assert all(torch.equal(v,initial[k]) for k,v in parentstate.items());model=t.make(vocab,initial);cache=teachers[r['seed']]
  # Independent double-precision KL arithmetic on an actual initial minibatch.
  batch=draws[str(r['seed'])][0]['expanded'];model.eval();h,pitch=logits(model,tensors,batch);mapped=teacher_index[batch];mask=mapped>=0;q=cache['logprob'][mapped[mask]];lp=pitch[mask].log_softmax(-1)
  actual=torch.nn.functional.kl_div(lp,q,log_target=True,reduction='batchmean');expected=(q.double().exp()*(q.double()-lp.double())).sum(-1).mean();assert abs(float(actual)-float(expected))<2e-6
  opt,trace=t.train_run(model,tensors,[x['expanded'] for x in draws[str(r['seed'])][:576]],r['seed'],r['weight'],cache,teacher_index,expected=r);updates+=576
  saved=torch.load(io.BytesIO(ob),map_location='cpu',weights_only=True);assert saved['step']==576 and saved['losses']==r['losses'] and saved['kls']==r['kls'] and saved['anchor_counts']==r['anchor_counts']
  t.e.c.t.b.t.role.same_tree(model.state_dict(),load(wb));t.e.c.t.b.t.role.same_tree(opt.state_dict(),saved['optimizer']);assert torch.equal(torch.get_rng_state(),saved['rng'])
  assert torch.equal(model.pitch.weight,initial['pitch.weight']) and torch.equal(model.pitch.bias,initial['pitch.bias'])
  assert t.e.source_scores(model,records,tensors,old_count)==r['source'];n,g=inspect(model,r['native'],cases,vocab);pairs+=n;regenerated+=g;n,g=inspect(model,r['F5'],f5cases,vocab,True);pairs+=n;regenerated+=g
  fail=t.e.compare(r['source'],r['native'],parent['source'],parent['native'])['failures']
  for d in ('old','new'):
   a=r['source']['old_TRAIN'][d]
   if a['repeat_exit']['correct']/a['repeat_exit']['n']<.7:fail.append(d+'/TRAINexit_below70pct')
   if a['repeat_continue']['correct']/a['repeat_continue']['n']<.9:fail.append(d+'/TRAINcontinue_below90pct')
   if a['background']['correct']<parent['source']['old_TRAIN'][d]['background']['correct']:fail.append(d+'/TRAINbackground')
  if sum(x['correct'] for x in r['source']['solo_TRAIN_L16'].values())<sum(x['correct'] for x in parent['source']['solo_TRAIN_L16'].values()):fail.append('soloTRAINaccuracy')
  oldF5=next(x for x in json.loads((t.R/'F5-visible-v341-audit.json').read_text())['results'] if x['label']==f"expanded-{r['seed']}-final")['summaries']
  for policy in ('sample','greedy'):
   for key in ('visible_same8','visible_same24'):
    if r['F5']['summaries'][policy][key]>oldF5[policy][key]:fail.append('F5/'+policy+'/'+key)
  assert fail==r['failures'] and (not fail)==r['passes_retention']
  results.append(dict(label=r['label'],all_training_replayed_cross_process_exact=True,all_source_and_gates_recomputed=True,full_TRAIN_anchor_KL_after=full_KL(model,tensors,cache)))
  print('VERIFIED',r['label'],results[-1]['full_TRAIN_anchor_KL_after'],flush=True)
 comparisons=[]
 for seed in (17,29):
  a=next(r for r in reports if r['seed']==seed and r['arm']=='control');b=next(r for r in reports if r['seed']==seed and r['arm']=='retain');parent=json.loads((t.R/f'solo-expansion-v340-expanded-{seed}.json').read_text());g=lambda x:x['development']['old']['16']['cohorts']['repeat_continue']['correct']
  comparisons.append(dict(seed=seed,retain_vs_control=t.e.compare(b['source'],b['native'],a['source'],a['native']),genuine_gain_atleast8=g(b['source'])>=max(g(a['source']),g(parent['source']))+8))
 assert comparisons==index['comparisons'] and updates==2304 and pairs==17568 and regenerated==960
 t.e.c.t.b.t.role.write(t.R/'retain-vocal-v342-verification.json',dict(complete=True,independent_cross_process_replay_updates=updates,actual_candidate_updates=2304,
  all_old_input_tensors_bit_identical_to_original=True,teacher_anchor_rows_per_seed=13803,all_anchors_TRAIN_only_and_past_only=True,teacher_cache_live_logprob_tolerance=2e-5,
  teacher_DEV_reference_only=teacher_reference,normalized_teacher_probabilities_and_KL_arithmetic_verified=True,full_initial_final_optimizer_archives_verified=4,
  main_and_F5_native_pairs_structurally_checked=pairs,selected_pairs_regenerated_exact=regenerated,other_pairs_not_independently_regenerated=True,results=results,installed=False,musicality_verified=False))
if __name__=='__main__':main()
