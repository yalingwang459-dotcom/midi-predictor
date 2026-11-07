#!/usr/bin/env python3
"""Matched per-target versus per-work loss weighting, fixed meter-on inputs."""
import gzip,hashlib,importlib.util,json,random,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from training.relative_written_attack import representation_features,masked_heads
from training.meter_written_attack import MeterWrittenModel
from training.observed_meter import timing_trace,advance,vector
from training.grace_notation import encode_written_events
from training.work_balanced_objective import work_weights as compute_work_weights
ROOT=Path(__file__).resolve().parents[1]
def load_sources():
 sources={};paths=[]
 p=ROOT/'training/source-candidates/quantz/notation-structure-quarantined.json';q=json.loads(p.read_text());paths.append(p)
 for x in q['relations']:sources[q['canonical_work'],x['source_variable']]=x['all_notation_events']
 p=ROOT/'training/source-candidates/giuliani-op38/named-voices-quarantined.json';g=json.loads(p.read_text());paths.append(p)
 for x in g['voices']:
  if x['source_voice']=='upperVoice':sources[g['canonical_work'],x['role']+':upperVoice']=x['events']
 for slug in ['cpe-wq132','quantz-capricio','bach-1005-allegro','bach-1006-gigue']:
  p=ROOT/'training/source-candidates'/slug/('spacing-events-quarantined.json' if slug in ['cpe-wq132','bach-1006-gigue'] else 'notation-events-quarantined.json');x=json.loads(p.read_text());paths.append(p)
  for key,events in x['streams'].items():sources[x['canonical_work'],slug+':stream'+key]=events
 return sources,paths

def prepare(rows):
 sources,paths=load_sources();cache={};audit=[];views=[];states=[];timings=[]
 for row in rows:
  key=row['canonical_work'],row['source_line']
  if key not in cache:
   tokens,trace=encode_written_events(sources[key],include_silence=True);tv,sv,resets=timing_trace(tokens,trace);cache[key]=tokens,tv,sv
   audit.append(dict(work=key[0],source_line=key[1],observed_score_phase_resets=resets))
  tokens,tv,sv=cache[key];p=row['source_previous_event_index'];t=row['source_target_event_index'];start=max(0,p-63)
  assert tokens[start:p+1]==row['observed'] and tokens[t]==row['target']
  views.append([a+b for a,b in zip(representation_features(row['observed'],'relative'),tv[start:p+1])]);timings.append(tv[start:p+1]);states.append(sv[p])
 return views,timings,states,audit,{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

def wait(row):
 from fractions import Fraction
 return str(sum((Fraction(t['written_duration_quarters']) for t in row['target_intervening_timing']),Fraction(0)))

def batch(rows,ids,views,dv,wv):
 lengths=torch.tensor([len(views[i]) for i in ids]);x=torch.zeros(len(ids),max(lengths),8);x[:,:,1]=5
 for at,i in enumerate(ids):x[at,:len(views[i])]=torch.tensor(views[i])
 anchors=torch.tensor([rows[i]['observed'][-1]['pitch'] for i in ids]);y=torch.tensor([[rows[i]['target']['pitch']-rows[i]['observed'][-1]['pitch']+127,int(rows[i]['target']['role']=='grace'),dv.get(rows[i]['target']['written_duration_quarters'],0),wv.get(wait(rows[i]),0)] for i in ids]);return x,lengths,y,anchors

def evaluate(m,rows,ids,views,dv,wv):
 m.eval();correct=[0]*4;joint=0;nll=0;perwork={}
 with torch.no_grad():
  for at in range(0,len(ids),128):
   chunk=ids[at:at+128];x,n,y,a=batch(rows,chunk,views,dv,wv);z=masked_heads(m,x,n,a,'relative');pred=torch.stack([head.argmax(-1) for head in z],-1);correct=[c+int((pred[:,j]==y[:,j]).sum()) for j,c in enumerate(correct)];joint+=int((pred==y).all(-1).sum());nll+=sum(float(F.cross_entropy(head,y[:,j],reduction='sum')) for j,head in enumerate(z))
   for k,i in enumerate(chunk):
    v=perwork.setdefault(rows[i]['canonical_work'],dict(n=0,pitch_correct=0));v['n']+=1;v['pitch_correct']+=int(pred[k,0]==y[k,0])
 return dict(n=len(ids),pitch_accuracy=correct[0]/len(ids),role_accuracy=correct[1]/len(ids),duration_accuracy=correct[2]/len(ids),wait_accuracy=correct[3]/len(ids),joint_accuracy=joint/len(ids),sum_head_nll=nll/len(ids),per_work=perwork)

def rollout(m,row,timing,state,durations,waits,meter_on):
 context=list(row['observed']);timing=list(timing);meter=state['meter'];phase=state['phase_quarters'];out=[];m.eval()
 with torch.no_grad():
  for _ in range(96):
   x=torch.tensor([[a+(b if meter_on else [0.]*5) for a,b in zip(representation_features(context,'relative'),timing)]]);z=masked_heads(m,x,torch.tensor([len(context)]),torch.tensor([context[-1]['pitch']]),'relative');p,r,d,w=[int(head.argmax()) for head in z]
   if d==0 or w==0:return dict(events=out,stopped='unknown_timing_class',same24=any(len({e['pitch'] for e in out[i:i+24]})==1 for i in range(max(0,len(out)-23))))
   phase=advance(meter,phase,context[-1]);token=dict(role='grace' if r else 'note',pitch=context[-1]['pitch']+p-127,written_duration_quarters=durations[d]);assert 0<=token['pitch']<=127
   if waits[w]!='0':
    rest=dict(role='rest',pitch=None,written_duration_quarters=waits[w]);context.append(rest);timing.append(vector(meter,phase));phase=advance(meter,phase,rest)
   context.append(token);timing.append(vector(meter,phase));context=context[-64:];timing=timing[-64:];out.append(dict(**token,wait_quarters=waits[w]))
 return dict(events=out,stopped=None,same24=any(len({e['pitch'] for e in out[i:i+24]})==1 for i in range(73)))

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);run=ROOT/'training/runs/work-balanced-v96';run.mkdir(exist_ok=False);previous=json.loads((ROOT/'training/reports/relative-attacks-v92-protocol.json').read_text());raw=gzip.decompress((ROOT/'training/research-archives/spacing-events-v90/review-records.jsonl.gz').read_bytes());assert hashlib.sha256(raw).hexdigest()==previous['data_sha256'];rows=[json.loads(s) for s in raw.splitlines()];full,timings,states,audit,hashes=prepare(rows);train=[i for i,r in enumerate(rows) if r['canonical_work'] in previous['train_work_groups']];val=[i for i,r in enumerate(rows) if r['canonical_work'] in previous['validation_work_groups']];assert len(train)==4274 and len(val)==1673
 durations,waits=previous['durations'],previous['waits'];dv={v:i for i,v in enumerate(durations)};wv={v:i for i,v in enumerate(waits)};lookup={(r['canonical_work'],r['source_line'],r['source_target_event_index']):i for i,r in enumerate(rows)};roster=[lookup[r['canonical_work'],r['source_line'],r['source_target_event_index']] for r in previous['roster']]
 protocol=dict(previous);protocol.update(variants=['per_target','per_work'],representation_scope='Fixed v94 meter-on relative full-history input; only training loss weights differ.',meter_features=['sin_main_bar_phase','cos_main_bar_phase','meter_numerator/16','meter_denominator/16','log1p_bar_quarters'],observed_state_scope='Cumulative past main durations, initial observed pickup/meter, and currently observed score-placement resets. No future grace offset, target phase or future source schedule.',source_hashes=hashes,source_phase_audit=audit,rollout_clock='Seed from last observed placement, then generated main durations/waits only; grace advances zero; last known meter held fixed. No future source resets.',loss='v92 next-attack objective only; no auxiliary future heads')
 from collections import Counter
 counts=Counter(rows[i]['canonical_work'] for i in train);work_weights=compute_work_weights([rows[i]['canonical_work'] for i in train]);assert abs(sum(work_weights[rows[i]['canonical_work']] for i in train)/len(train)-1)<1e-10
 protocol.update(training_work_counts=dict(counts),training_work_weights=work_weights,weight_scope='Fixed inverse-work target counts, mean weight1; all original rows once/epoch, no resampling or interval-class weighting.',expanded_candidates_used=False)
 (ROOT/'training/reports/work-balanced-v96-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');results=[];start=time.time()
 for seed in protocol['seeds']:
  torch.manual_seed(seed);initial=MeterWrittenModel(len(durations),len(waits)).state_dict()
  for variant in protocol['variants']:
   meter_on=True;views=full if meter_on else [[v[:3]+[0.]*5 for v in x] for x in full];m=MeterWrittenModel(len(durations),len(waits));m.load_state_dict(initial);opt=torch.optim.AdamW(m.parameters(),lr=protocol['learning_rate']);rng=random.Random(seed);logs=[];steps=0
   for epoch in range(protocol['epochs']):
    order=list(train);rng.shuffle(order);m.train();total=0
    for at in range(0,len(order),protocol['batch']):
     ids=order[at:at+protocol['batch']];x,n,y,a=batch(rows,ids,views,dv,wv);z=masked_heads(m,x,n,a,'relative');loss=sum((1 if j==0 else .3)*F.cross_entropy(head,y[:,j]) for j,head in enumerate(z))
     if variant=='per_work':
      individual=sum((1 if j==0 else .3)*F.cross_entropy(head,y[:,j],reduction='none') for j,head in enumerate(z));weights=torch.tensor([work_weights[rows[i]['canonical_work']] for i in ids]);loss=(individual*weights).mean()
     opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();steps+=1;total+=float(loss.detach())*len(ids)
    logs.append(dict(epoch=epoch+1,loss=total/len(train)));print(seed,variant,logs[-1],flush=True)
   metrics=evaluate(m,rows,val,views,dv,wv);training=evaluate(m,rows,train,views,dv,wv);cases=[dict(roster_index=k,**rollout(m,rows[i],timings[i],states[i],durations,waits,meter_on)) for k,i in enumerate(roster)];file=ROOT/f'training/weights/research/work-balanced-v96-{variant}-seed{seed}.safetensors';save_file(m.state_dict(),str(file));torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=rng.getstate(),torch_rng=torch.get_rng_state(),protocol=protocol),run/f'{variant}-seed{seed}-resume.pt');results.append(dict(seed=seed,variant=variant,parameters=sum(p.numel() for p in m.parameters()),updates=steps,epochs=logs,train=training,validation=metrics,weight_path=str(file.relative_to(ROOT)),weight_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),rollout_same24=sum(c['same24'] for c in cases),rollout_unknown_stops=sum(c['stopped'] is not None for c in cases),rollouts=cases));print('FINAL',seed,variant,metrics,flush=True)
 report=dict(status='FIXED_CORPUS_WORK_WEIGHT_ABLATION_NOT_MUSIC_APPROVAL',protocol=protocol,results=results,seconds=time.time()-start,optimizer_updates=sum(r['updates'] for r in results),research_training_performed=True,production_corpus_admitted=False,music_quality_verified=False,installed=False);(ROOT/'training/reports/work-balanced-v96-training.json').write_text(json.dumps(report,indent=2)+'\n');print('COMPLETE',[(r['seed'],r['variant'],r['validation']['pitch_accuracy'],r['rollout_same24']) for r in results],flush=True)
if __name__=='__main__':main()
