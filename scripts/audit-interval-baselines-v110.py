#!/usr/bin/env python3
"""Frozen neural pitch heads versus simple TRAIN-only conditional interval counts."""
import hashlib,importlib.util,json,math,sys,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.interval_count_baseline import IntervalCounts
from training.register_written_attack import RegisterWrittenModel,batch,rollout
from training.relative_written_attack import masked_heads
from training.attack_rollout_diagnostics import diagnose

def sha(b):return hashlib.sha256(b).hexdigest()
def setup():
 spec=importlib.util.spec_from_file_location('v106',ROOT/'scripts/train-horn-expansion-v106.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m.setup()
def finish(n,correct,nll,repeat,modes,per):
 return dict(n=n,pitch_accuracy=correct/n,pitch_nll=nll/n,mode_repeat_fraction=repeat/n,mean_mode_probability=modes/n,per_work={key:dict(n=x[0],pitch_accuracy=x[1]/x[0],pitch_nll=x[2]/x[0]) for key,x in per.items()})
def count_metrics(model,order,rows,ids):
 correct=repeat=0;nll=modes=0.;per=defaultdict(lambda:[0,0,0.])
 for i in ids:
  row=rows[i];p=model.probabilities(row['observed'],order);target=row['target']['pitch']-row['observed'][-1]['pitch']+127;mode=int(p.argmax());loss=-math.log(p[target]);good=int(mode==target);correct+=good;nll+=loss;repeat+=mode==127;modes+=p[mode];v=per[row['canonical_work']];v[0]+=1;v[1]+=good;v[2]+=loss
 return finish(len(ids),correct,nll,repeat,modes,per)
def neural_metrics(model,rows,ids,views,dv,wv):
 correct=repeat=0;nll=modes=0.;per=defaultdict(lambda:[0,0,0.]);model.eval()
 with torch.no_grad():
  for start in range(0,len(ids),128):
   chunk=ids[start:start+128];x,n,y,a=batch(rows,chunk,views,dv,wv);z=masked_heads(model,x,n,a,'relative')[0];lp=z.log_softmax(-1);probs=lp.exp();pred=z.argmax(-1)
   for k,i in enumerate(chunk):
    target=int(y[k,0]);mode=int(pred[k]);loss=-float(lp[k,target]);good=int(mode==target);correct+=good;nll+=loss;repeat+=mode==127;modes+=float(probs[k,mode]);v=per[rows[i]['canonical_work']];v[0]+=1;v[1]+=good;v[2]+=loss
 return finish(len(ids),correct,nll,repeat,modes,per)
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);started=time.time();_,_,rows,old,val,new,views,timings,states,roster,durations,waits,source=setup();prior=json.loads((ROOT/'training/reports/horn-expansion-v106-training.json').read_text());parents=[r for r in prior['results'] if r['variant']=='expanded'];orders=[0,1,2,4];weighted=[(i,8700/len(old)) for i in old]+[(i,8700/len(new)) for i in new];assert {rows[i]['split_group'] for i,_ in weighted}.isdisjoint({rows[i]['split_group'] for i in val});run=ROOT/'training/research-archives/interval-baselines-v110';run.mkdir(exist_ok=False)
 protocol=dict(experiment='v110 frozen reference baseline audit; no new neural training or app integration',orders=orders,prior_mass=8.,unigram_uniform_mass=1.,training_rows=len(weighted),weighted_mass=17400.,training_weighting='Unique positions once; cohort importance weights sum8700old and8700new, matching v106 50/50 recent mixture without treating repeated epochs as independent observations.',context='Only up to last4observed pitch intervals within the same last64notation-event window. No key/artist/source lookup, future note or source phrase path.',comparison='Neural models have richer duration/role/register/clock features and historical pretraining. This is a reference baseline, not a matched neural architecture/optimization causal experiment.',validation='Same reused two-work heldout set; no tuning of order/masses from validation. Every predefined order reported.',rollout='Research pitch-policy baseline only: original frozen neural role/duration/wait heads retained for each seed. Neural timing sees each resulting self-fed prefix. Counts are one shared statistical model, not independently trained per neural seed.',decoder='Raw probability argmax, original physical MIDI bound support only. No repeat ban, preferred direction, corrected pitch, temperature, sampling, retries or best example selection.',limitations='Short ngram conditionals can incidentally regenerate source fragments. No musicality/creative/generalization approval; no claim of solving pitch completion through source phrase retrieval.',source_record_sha256=source['uncompressed_sha256'],neural_parents=[dict(seed=p['seed'],weight_path=p['learning_curve'][-1]['weight_path'],weight_sha256=p['learning_curve'][-1]['weight_sha256']) for p in parents])
 (ROOT/'training/reports/interval-baselines-v110-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');counts=IntervalCounts(4,8.,1.).fit(rows,weighted);payload=counts.payload();file=run/'count-model.json';file.write_text(json.dumps(payload,separators=(',',':'))+'\n');count_results=[];dv={v:i for i,v in enumerate(durations)};wv={v:i for i,v in enumerate(waits)}
 for order in orders:
  result=dict(order=order,old_train=count_metrics(counts,order,rows,old),new_train=count_metrics(counts,order,rows,new),validation=count_metrics(counts,order,rows,val));count_results.append(result);print('COUNTS',order,'validation',result['validation']['pitch_accuracy'],'nll',result['validation']['pitch_nll'],flush=True)
 neural=[];rollouts=[]
 for parent in parents:
  seed=parent['seed'];point=parent['learning_curve'][-1];path=ROOT/point['weight_path'];assert sha(path.read_bytes())==point['weight_sha256'];model=RegisterWrittenModel(len(durations),len(waits));model.load_state_dict(load_file(str(path)));metrics=dict(seed=seed,old_train=neural_metrics(model,rows,old,views,dv,wv),new_train=neural_metrics(model,rows,new,views,dv,wv),validation=neural_metrics(model,rows,val,views,dv,wv));assert metrics['validation']['pitch_accuracy']==point['validation']['pitch_accuracy'];neural.append(metrics)
  for kind in ['neural',*orders]:
   cases=[]
   for k,i in enumerate(roster):
    policy=None if kind=='neural' else lambda context,order=kind:int(counts.probabilities(context,order).argmax());case=dict(roster_index=k,**rollout(model,rows[i],timings[i],states[i],durations,waits,True,pitch_policy=policy));cases.append(case)
   if kind=='neural':assert cases==point['rollouts']
   ds=[diagnose(c['events']) for c in cases];rollouts.append(dict(seed=seed,pitch_model=kind,same24=sum(d['longest_same_pitch_run']>=24 for d in ds),persistent_cycles=sum(any(p['maximum_full_repetitions']*p['period_attacks']>=24 for p in d['pitch_cycles']) for d in ds),bound_cases=sum(d['physical_midi_bound_attacks']>0 for d in ds),unknown_stops=sum(c['stopped'] is not None for c in cases),cases=cases,diagnostics=ds));print('ROLLOUT',seed,kind,{key:rollouts[-1][key] for key in ['same24','persistent_cycles','bound_cases','unknown_stops']},flush=True)
  assert sha(path.read_bytes())==point['weight_sha256']
 report=dict(protocol=protocol,count_model_sha256=sha(file.read_bytes()),count_models=count_results,neural_models=neural,rollouts=rollouts,seconds=time.time()-started,all_parent_replays_exact=True,all_neural_weights_unchanged=True,new_neural_optimizer_updates=0,count_model_fitted=True,music_quality_verified=False,installed=False,decision='DIAGNOSTIC_REFERENCE_ONLY_NO_PROMOTION');(ROOT/'training/reports/interval-baselines-v110-audit.json').write_text(json.dumps(report,indent=2)+'\n');print('COMPLETE',flush=True)
if __name__=='__main__':main()
