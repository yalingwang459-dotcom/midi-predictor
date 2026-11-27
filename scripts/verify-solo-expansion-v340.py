"""Independent full optimizer replay, complete-position draws and visible-note checks."""
import collections,gzip,hashlib,importlib.util,io,json,random,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('trial',ROOT/'scripts/train-solo-expansion-v340.py');t=importlib.util.module_from_spec(sp);sp.loader.exec_module(t)
from training.wide_note_model_v336 import WideNoteModel
from training.studio_task_learning import flags
ps=importlib.util.spec_from_file_location('patterns',ROOT/'scripts/audit-relative-patterns-v330.py');patterns=importlib.util.module_from_spec(ps);ps.loader.exec_module(patterns)

def independent_visible(prefix,generated):
 notes=prefix+generated;boundary=len(prefix);longest=0;alternating=False
 for end in range(boundary,len(notes)):
  start=end
  while start>0 and notes[start-1]==notes[end]:start-=1
  longest=max(longest,end-start+1)
  if end>=7:
   w=notes[end-7:end+1]
   if len(set(w))==2 and all(w[i]==w[i+2] for i in range(6)):alternating=True
 return dict(prefix_notes=len(prefix),generated_notes=len(generated),longest_same_run_touching_generated=longest,same8_touching_generated=longest>=8,same24_touching_generated=longest>=24,alternating8_touching_generated=alternating)

def inspect_native(model,info,cases,store,regenerate=True):
 path=t.A/info['archive'];assert t.c.t.b.t.role.sha(path)==info['sha256'];data=json.loads(gzip.decompress(path.read_bytes()));summary=[];pair_count=regen=0;pattern_result={}
 for policy,rows in data.items():
  assert len(rows)==(110 if policy=='sample' else 55)
  assert len({x['name'] for x in rows})==len(rows)
  measures=[]
  for r in rows:
   pitches=[x['on']['pitch'] for x in r['pairs']];prefix=[e['pitch'] for e in cases[r['name']]['events'][::2]]
   assert r['flags']==flags(pitches) and r['visible']==independent_visible(prefix,pitches) and len(r['pairs'])==24
   for pair in r['pairs']:
    on,off=pair['on'],pair['off'];assert on['inst']==off['inst']==1 and on['pitch']==off['pitch'] and 0<=on['pitch']<128 and 0<on['vel']<=127 and off['vel']==0 and on['time']>=0 and off['time']>0;pair_count+=1
   measures.append(patterns.measure(pitches))
  for suite in ('primary80','short30'):
   rr=[r for r in rows if r['suite']==suite];summary.append(dict(policy=policy,suite=suite,n=len(rr),flags={k:sum(r['flags'][k] for r in rr) for k in ('same4','same8','alternating8')},visible={k:sum(r['visible'][k] for r in rr) for k in ('same8_touching_generated','same24_touching_generated','alternating8_touching_generated')},max_visible_same=max(r['visible']['longest_same_run_touching_generated'] for r in rr)))
  if regenerate:
   torch.set_num_threads(1)
   for i in (0,len(rows)//2,len(rows)-1):
    r=rows[i];assert t.attach(t.c.t.b.t.generate(model,cases[r['name']],store,policy),cases[r['name']])==r;regen+=24
  pattern_result[policy]=dict(n=len(rows),direction8=sum(r['strict_direction_8plus'] for r in measures),primitive_period4=sum(bool(r['primitive_pitch_motif_three_repetitions']['4']) for r in measures),max_visible_same=max(r['visible']['longest_same_run_touching_generated'] for r in rows))
 assert summary==info['summaries'];return pair_count,regen,pattern_result

def main():
 records,vocab,tensors,old_count,positions,lookup=t.setup();p=json.loads((t.R/'solo-expansion-v340-protocol.json').read_text());assert t.c.t.b.t.role.sha(ROOT/'scripts/train-solo-expansion-v340.py')==p['implementation_sha256'] and t.c.t.b.t.role.sha(ROOT/'training/visible_repetition_v340.py')==p['visible_metric_sha256']
 assert t.c.t.b.t.role.sha(t.R/'solo-expansion-v339-protocol.json')==p['dataset_preparation_sha256'] and t.c.t.b.t.role.sha(t.R/'solo-expansion-v339-verification.json')==p['source_verification_sha256'] and t.c.t.b.t.role.sha(t.DATA/'train-vocabulary.json')==p['vocabulary_sha256']
 dp=t.R/'solo-expansion-v340-draws.json';assert t.c.t.b.t.role.sha(dp)==p['draws_sha256'];draws=json.loads(dp.read_text());coverage={}
 for seed,batches in draws.items():
  assert len(batches)==1152;observed=[]
  for pair in batches:
   a,b=pair['control'],pair['expanded'];assert len(a)==len(b)==72 and a[:30]==b[:30] and a[48:]==b[48:]
   assert all(records[i]['metadata']['split']=='train' for i in a+b)
   for length in t.LENGTHS:
    assert sum(records[i]['metadata']['domain']=='old' and records[i]['metadata']['requested_length']==length for i in a[:24])==4
    assert sum(records[i]['metadata']['domain']=='new' and records[i]['metadata']['requested_length']==length for i in a[24:30])==1
    assert sum(records[i]['metadata']['domain']=='new' and records[i]['metadata']['requested_length']==length for i in a[30:48])==3
    assert sum(records[i]['metadata']['domain']=='solo' and records[i]['metadata']['requested_length']==length for i in b[30:48])==3
   for domain in ('old','new'):
    for kind in ('repeat_exit','repeat_continue'):assert sum(records[i]['metadata']['domain']==domain and records[i]['metadata']['source_fullhistory_kind']==kind and records[i]['metadata']['requested_length']==16 for i in a[48:])==6
   observed.extend(records[i]['metadata']['source_row'] for i in b[30:48])
  # Independently reconstruct uninterrupted shuffled permutations, including batch tails.
  rng=random.Random(int(seed)+340999);expected=[]
  while len(expected)<len(observed):
   order=list(range(len(positions)));rng.shuffle(order);expected.extend(order)
  assert expected[:len(observed)]==observed
  counts=collections.Counter(observed);assert set(counts)==set(range(19783)) and len(observed)==20736 and min(counts.values())==1 and max(counts.values())==2
  coverage[seed]=dict(new_queries=len(observed),unique_positions=len(counts),minimum=1,maximum=2,context_views_not_all_six=True)
 nativep=json.loads((t.R/'macro-native-v325-protocol.json').read_text());cases={x['name']:x for x in nativep['cases']};index=json.loads((t.R/'solo-expansion-v340-training.json').read_text());reports=[];results=[];updates=pairs=regenerated=0;baselines={}
 for item in index['results']:
  r=json.loads((t.R/item['report']).read_text());reports.append(r);assert r['protocol_sha256']==t.c.t.b.t.role.sha(t.R/'solo-expansion-v340-protocol.json')
  parent_path=t.R/f"canonical-wide-v338-seed{r['seed']}.json";assert t.c.t.b.t.role.sha(parent_path)==p['parents'][str(r['seed'])];parent=json.loads(parent_path.read_text())
  with tarfile.open(t.c.A/parent['archive']) as tar:parent_state=load(tar.extractfile('model.safetensors').read())
  archive=t.A/r['archive'];assert t.c.t.b.t.role.sha(archive)==r['archive_sha256']
  with tarfile.open(archive) as tar:ib=tar.extractfile('initial.safetensors').read();wb=tar.extractfile('model.safetensors').read();ob=tar.extractfile('optimizer.pt').read()
  assert hashlib.sha256(ib).hexdigest()==r['initial_sha256'] and hashlib.sha256(wb).hexdigest()==r['weights_sha256'] and hashlib.sha256(ob).hexdigest()==r['optimizer_sha256']
  model=t.make(vocab,parent_state);initial=load(ib);assert all(torch.equal(v,initial[k]) for k,v in model.state_dict().items())
  if r['seed'] not in baselines:
   baseline=t.source_scores(model,records,tensors,old_count);assert baseline==r['baseline_source'];n,g,_=inspect_native(model,r['baseline_native'],cases,vocab);pairs+=n;regenerated+=g;baselines[r['seed']]=(r['initial_sha256'],baseline,r['baseline_native'])
  else:assert baselines[r['seed']]==(r['initial_sha256'],r['baseline_source'],r['baseline_native'])
  model.load_state_dict(initial,strict=True);opt,losses=t.run(model,tensors,[x[r['arm']] for x in draws[str(r['seed'])]],r['seed'],expected=r['losses']);updates+=1152
  expected=torch.load(io.BytesIO(ob),weights_only=True,map_location='cpu');assert expected['step']==1152 and expected['losses']==r['losses'];t.c.t.b.t.role.same_tree(model.state_dict(),load(wb));t.c.t.b.t.role.same_tree(opt.state_dict(),expected['optimizer']);assert torch.equal(torch.get_rng_state(),expected['rng'])
  assert torch.equal(model.pitch.weight,initial['pitch.weight']) and torch.equal(model.pitch.bias,initial['pitch.bias'])
  assert t.source_scores(model,records,tensors,old_count)==r['source'];n,g,patterns_=inspect_native(model,r['native'],cases,vocab);pairs+=n;regenerated+=g
  fail=t.compare(r['source'],r['native'],r['baseline_source'],r['baseline_native'])['failures']
  for d in ('old','new'):
   a=r['source']['old_TRAIN'][d]
   if a['repeat_exit']['correct']/a['repeat_exit']['n']<.7:fail.append(d+'/TRAINexit_below70pct')
   if a['repeat_continue']['correct']/a['repeat_continue']['n']<.9:fail.append(d+'/TRAINcontinue_below90pct')
   if a['background']['correct']<r['baseline_source']['old_TRAIN'][d]['background']['correct']:fail.append(d+'/TRAINbackground')
  assert fail==r['failures'] and (not fail)==r['passes_retention'];results.append(dict(label=r['label'],all_training_replayed_cross_process_exact=True,all_source_and_gates_verified=True,patterns=patterns_));print('VERIFIED',r['label'],flush=True)
 comparisons=[]
 for seed in (17,29):
  a=next(r for r in reports if r['seed']==seed and r['arm']=='control');b=next(r for r in reports if r['seed']==seed and r['arm']=='expanded')
  def acc(r,initial=False):
   scores=r['baseline_source' if initial else 'source']['solo_TRAIN_L16'];return sum(x['correct'] for x in scores.values())/sum(x['n'] for x in scores.values())
  comparisons.append(dict(seed=seed,expanded_vs_control=t.compare(b['source'],b['native'],a['source'],a['native']),new_solo_TRAIN_accuracy=acc(b),control_solo_TRAIN_accuracy=acc(a),initial_solo_TRAIN_accuracy=acc(b,True),TRAINgain_atleast2pp=acc(b)>=max(acc(a),acc(b,True))+.02))
 assert comparisons==index['comparisons'] and updates==4608 and pairs==23760 and regenerated==864
 t.c.t.b.t.role.write(t.R/'solo-expansion-v340-verification.json',dict(complete=True,independent_cross_process_replay_updates=updates,actual_candidate_updates=4608,source_position_sampler_verified=coverage,
  initial_and_final_native_pairs_structurally_checked=pairs,selected_pairs_regenerated_exact=regenerated,other_pairs_not_independently_regenerated=True,full_initial_final_optimizer_archives_verified=4,
  prefix_visible_statistics_independently_verified=True,all_source_and_gates_recomputed=True,results=results,pattern_scope='Exploratory pattern descriptions, not musicality acceptance.',installed=False,musicality_verified=False))
if __name__=='__main__':main()
