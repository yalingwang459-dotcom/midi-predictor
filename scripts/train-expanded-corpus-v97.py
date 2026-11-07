#!/usr/bin/env python3
"""2x2 fixed/expanded corpus x target/work loss; matched update budget and vocabulary."""
import gzip,hashlib,importlib.util,json,sys,time
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from training.meter_written_attack import MeterWrittenModel
from training.relative_written_attack import representation_features,masked_heads
from training.observed_meter import timing_trace
from training.grace_notation import encode_written_events
from training.work_balanced_objective import work_weights
from training.fixed_update_batches import fixed_batches
ROOT=Path(__file__).resolve().parents[1]
def load_base():
 spec=importlib.util.spec_from_file_location('meter',ROOT/'scripts/train-meter-attacks-v94.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def prepare(rows,base):
 sources,paths=base.load_sources()
 for number in ['02','04','23']:
  slug='division-violin-'+number;p=ROOT/'training/source-candidates'/slug/'notation-events-quarantined.json';x=json.loads(p.read_text());assert x['source_roles']=={'0':'violin','1':'groundbass'};sources[x['canonical_work'],slug+':violin']=x['streams']['0'];paths.append(p)
 cache={};views=[];timings=[];states=[]
 for row in rows:
  key=row['canonical_work'],row['source_line']
  if key not in cache:
   tokens,trace=encode_written_events(sources[key],include_silence=True);tv,sv,resets=timing_trace(tokens,trace);cache[key]=tokens,tv,sv
  tokens,tv,sv=cache[key];p=row['source_previous_event_index'];t=row['source_target_event_index'];start=max(0,p-63);assert tokens[start:p+1]==row['observed'] and tokens[t]==row['target'];views.append([a+b for a,b in zip(representation_features(row['observed'],'relative'),tv[start:p+1])]);timings.append(tv[start:p+1]);states.append(sv[p])
 return views,timings,states,{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);base=load_base();previous=json.loads((ROOT/'training/reports/work-balanced-v96-protocol.json').read_text());run=ROOT/'training/runs/expanded-corpus-v97';run.mkdir(exist_ok=False);raw=gzip.decompress((ROOT/'training/research-archives/spacing-events-v90/review-records.jsonl.gz').read_bytes());newraw=gzip.decompress((ROOT/'training/research-archives/division-sources-v96/review-records.jsonl.gz').read_bytes());newmeta=json.loads((ROOT/'training/reports/division-sources-v96-audit.json').read_text());assert hashlib.sha256(raw).hexdigest()==previous['data_sha256'] and hashlib.sha256(newraw).hexdigest()==newmeta['uncompressed_sha256'];oldrows=[json.loads(s) for s in raw.splitlines()];newrows=[json.loads(s) for s in newraw.splitlines()];rows=oldrows+newrows;oldtrain=[i for i,r in enumerate(oldrows) if r['canonical_work'] in previous['train_work_groups']];val=[i for i,r in enumerate(oldrows) if r['canonical_work'] in previous['validation_work_groups']];expanded=oldtrain+list(range(len(oldrows),len(rows)));assert len(oldtrain)==4274 and len(expanded)==5984 and len(val)==1673
 assert {rows[i]['split_group'] for i in expanded}.isdisjoint({rows[i]['split_group'] for i in val});assert all(rows[i]['split_group']=='Playford:DivisionViolin:1685' and rows[i]['source_line'].endswith(':violin') for i in range(len(oldrows),len(rows)))
 views,timings,states,hashes=prepare(rows,base);durations=['UNKNOWN']+sorted({rows[i]['target']['written_duration_quarters'] for i in expanded},key=Fraction);waits=['UNKNOWN']+sorted({base.wait(rows[i]) for i in expanded},key=Fraction);dv={v:i for i,v in enumerate(durations)};wv={v:i for i,v in enumerate(waits)};lookup={(r['canonical_work'],r['source_line'],r['source_target_event_index']):i for i,r in enumerate(rows)};assert len(lookup)==len(rows);roster=[lookup[r['canonical_work'],r['source_line'],r['source_target_event_index']] for r in previous['roster']];protocol=dict(previous)
 protocol.update(variants=['fixed_target','fixed_work','expanded_target','expanded_work'],source_hashes=hashes,new_record_sha256=newmeta['uncompressed_sha256'],new_records=1710,expanded_train_records=len(expanded),expanded_train_work_groups=sorted({rows[i]['canonical_work'] for i in expanded}),expanded_train_split_groups=sorted({rows[i]['split_group'] for i in expanded}),durations=durations,waits=waits,common_vocabulary='Union of both TRAINING corpora only; shared by all arms. Adds duration4, so old v96 checkpoints are historical, not bitwise matched controls.',fixed_updates=204,budget_scope='Equal optimizer updates, batch128. Complete shuffled passes then partial pass; all actual exposures logged. Not equal epochs for unequal corpus sizes.',expanded_candidates_used=True,scope='New violin melodies over ground bass, not certified unaccompanied repertoire; all three titles stay in one training-only collection group.')
 protocol.pop('epochs',None);protocol.pop('training_work_counts',None);protocol.pop('training_work_weights',None);protocol.pop('weight_scope',None);(ROOT/'training/reports/expanded-corpus-v97-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');results=[];start=time.time()
 for seed in protocol['seeds']:
  torch.manual_seed(seed);initial=MeterWrittenModel(len(durations),len(waits)).state_dict()
  for variant in protocol['variants']:
   ids_pool=expanded if variant.startswith('expanded') else oldtrain;weighted=variant.endswith('_work');weights=work_weights([rows[i]['canonical_work'] for i in ids_pool]);m=MeterWrittenModel(len(durations),len(waits));m.load_state_dict(initial);opt=torch.optim.AdamW(m.parameters(),lr=protocol['learning_rate']);exposures=Counter();pass_coverage=defaultdict(set);logs=[];last_pass=-1;total=0.;count=0
   for step,(pass_index,ids) in enumerate(fixed_batches(ids_pool,seed,protocol['fixed_updates'],protocol['batch']),1):
    if pass_index!=last_pass:
     if last_pass>=0:logs.append(dict(pass_index=last_pass,records=count,mean_loss=total/count));print(seed,variant,logs[-1],flush=True)
     last_pass=pass_index;total=0.;count=0
    assert not pass_coverage[pass_index].intersection(ids);pass_coverage[pass_index].update(ids);exposures.update(rows[i]['canonical_work'] for i in ids);m.train();x,n,y,a=base.batch(rows,ids,views,dv,wv);z=masked_heads(m,x,n,a,'relative');loss=sum((1 if j==0 else .3)*F.cross_entropy(head,y[:,j]) for j,head in enumerate(z))
    if weighted:
     perrow=sum((1 if j==0 else .3)*F.cross_entropy(head,y[:,j],reduction='none') for j,head in enumerate(z));loss=(perrow*torch.tensor([weights[rows[i]['canonical_work']] for i in ids])).mean()
    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();total+=float(loss.detach())*len(ids);count+=len(ids)
   logs.append(dict(pass_index=last_pass,records=count,mean_loss=total/count));metrics=base.evaluate(m,rows,val,views,dv,wv);training=base.evaluate(m,rows,ids_pool,views,dv,wv);cases=[dict(roster_index=k,**base.rollout(m,rows[i],timings[i],states[i],durations,waits,True)) for k,i in enumerate(roster)];file=ROOT/f'training/weights/research/expanded-corpus-v97-{variant}-seed{seed}.safetensors';save_file(m.state_dict(),str(file));torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),seed=seed,updates=step,protocol=protocol,sampler_scope='Reproduce fixed_batches deterministic generator from seed, skip completed204updates for further continuation.'),run/f'{variant}-seed{seed}-resume.pt')
   results.append(dict(seed=seed,variant=variant,parameters=sum(p.numel() for p in m.parameters()),updates=step,training_records=len(ids_pool),training_work_counts=dict(Counter(rows[i]['canonical_work'] for i in ids_pool)),loss_weights=weights if weighted else {w:1. for w in weights},actual_record_exposures=dict(exposures),pass_coverage=[dict(pass_index=k,unique_source_records=len(v),complete=len(v)==len(ids_pool)) for k,v in pass_coverage.items()],loss_log=logs,train=training,validation=metrics,weight_path=str(file.relative_to(ROOT)),weight_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),rollout_same24=sum(c['same24'] for c in cases),rollout_unknown_stops=sum(c['stopped'] is not None for c in cases),rollouts=cases));print('FINAL',seed,variant,metrics,flush=True)
 report=dict(status='FIXED_EXPANDED_CORPUS_FACTORIAL_RESEARCH_ONLY',protocol=protocol,results=results,seconds=time.time()-start,optimizer_updates=sum(r['updates'] for r in results),research_training_performed=True,production_corpus_admitted=False,music_quality_verified=False,installed=False);(ROOT/'training/reports/expanded-corpus-v97-training.json').write_text(json.dumps(report,indent=2)+'\n');print('COMPLETE',[(m['seed'],m['variant'],m['validation']['pitch_accuracy'],m['rollout_same24']) for m in results],flush=True)
if __name__=='__main__':main()
