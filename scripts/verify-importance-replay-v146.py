#!/usr/bin/env python3
"""Verify authentic suffix observation, unchanged targets and exact optimizer half replay."""
import gzip, hashlib, importlib.util, io, json, sys
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import load_file,save
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.relative_pitch_code import RelativePitchCodeModel
from training.observed_meter import vector
from collections import Counter,deque
import random
from training.register_written_attack import batch,evaluate,rollout
from training.relative_written_attack import masked_heads
from training.fixed_size_batches import full_batches

def mod(name,path):
 s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def sha(b):return hashlib.sha256(b).hexdigest()
def equal(a,b):
 if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
 if isinstance(a,dict):return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
 if isinstance(a,(tuple,list)):return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
 return a==b

def independent_requests(seed,updates):
 rng=random.Random(seed);queue=deque();out=[]
 for _ in range(updates):
  short=[]
  while len(short)<64:
   if not queue:
    values=[1,2,4,8,16,32];rng.shuffle(values);queue.extend(values)
   short.append(queue.popleft())
  request=[];offset=0
  for size in (32,32,32,16,16):
   half=size//2;request.extend([64]*half);request.extend(short[offset:offset+half]);offset+=half
  out.append(request)
 return out

def independent_suffix_batch(rows,ids,views,requests,dv,wv):
 local=[];features=[]
 for i,length in zip(ids,requests):
  row=rows[i];tokens=row['observed'][-length:];original=views[i][-len(tokens):];view=[];previous=None
  for token,old in zip(tokens,original):
   v=list(old);pitch=token['pitch'];v[0]=255 if pitch is None or previous is None else pitch-previous+127
   if pitch is not None:previous=pitch
   view.append(v)
  local.append(dict(row,observed=tokens));features.append(view)
 result=batch(local,list(range(len(ids))),features,dv,wv)
 original=batch(rows,ids,views,dv,wv)
 assert torch.equal(result[2],original[2]) and torch.equal(result[3],original[3])
 return result

def independent_rare_batches(indices,seed):
 rng=random.Random(seed);queue=deque();result=[]
 for _ in range(512):
  selected=[]
  while len(selected)<16:
   if not queue:
    values=list(indices);rng.shuffle(values);queue.extend(values)
   selected.append(queue.popleft())
  result.append(selected)
 return result

def replace_independently(background,waits,durations,slots):
 out=list(background)
 for j,slot in enumerate(slots):out[slot]=(waits if j%2==0 else durations)[j//2]
 assert out[96:]==background[96:]
 return out

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 file=ROOT/'training/reports/importance-replay-v146-training.json';r=json.loads(file.read_text());assert r['complete'] and r['optimizer_updates']==1024;p=r['protocol'];assert p['loss_weights']==[1,.3,.3,.3]
 matched_path=ROOT/p['matched_control_path'];assert sha(matched_path.read_bytes())==p['matched_control_sha256'];matched=json.loads(matched_path.read_text());assert matched['complete']
 assert sha((ROOT/'training/reports/pause-duration-exposure-v145.json').read_bytes())==p['audit_sha256']
 assert p==json.loads((ROOT/'training/reports/importance-replay-v146-protocol.json').read_text())
 refpath=ROOT/p['reference_path'];assert sha(refpath.read_bytes())==p['reference_sha256'];ref=json.loads(refpath.read_text())
 data=mod('data_verify146','scripts/train-prefix-memory-v131.py')
 rows,old,horn,val,new,views,_,_,_,ds,ws,nd,nw,hashes,vocals=data.setup();assert hashes==p['source_hashes'] and nd==p['durations'] and nw==p['waits']
 base_ref=json.loads((ROOT/'training/reports/prefix-memory-v131-training.json').read_text());pool=base_ref['protocol']['pool_indices'];remaining=[i for i in old if i not in set(pool)]
 from training.source_motion_categories import observed_motion
 long=[i for i in vocals if observed_motion(rows[i]['observed'])['equal_attacks']>=8]
 assert len(long)==6
 from fractions import Fraction
 train=old+horn+new+vocals
 silence=[i for i in train if sum((Fraction(t['written_duration_quarters']) for t in rows[i]['target_intervening_timing']),Fraction(0))>0]
 changed=[i for i in train if Fraction(rows[i]['target']['written_duration_quarters'])!=Fraction(rows[i]['observed'][-1]['written_duration_quarters'])]
 assert silence==p['silence_indices'] and changed==p['duration_change_indices'] and len(silence)==480 and len(changed)==3303
 slots=[i for i in range(96) if 8<=i<14 or 24<=i<30 or 40<=i<46 or 56<=i<62 or 68<=i<72 or 84<=i<88]
 retained=[i for i in range(128) if i not in slots]
 assert slots==p['replacement_slots'] and retained==p['retained_slots']
 assert len(slots)==32 and len(retained)==96
 silence_set=set(silence);changed_set=set(changed)
 # Independent exact rational mixture, not the training helper.
 p0={i:Fraction(0) for i in train};q={i:Fraction(0) for i in train}
 for source,original,retained_count in [(old,32,20),(horn,32,20),(new,32,24),(pool,16,16),(vocals,16,16)]:
  for i in source:p0[i]+=Fraction(original,128*len(source));q[i]+=Fraction(retained_count,128*len(source))
 for source in [silence,changed]:
  for i in source:q[i]+=Fraction(16,128*len(source))
 assert sum(p0.values())==sum(q.values())==1 and all(q[i]>0 for i in train)
 importance={i:float(p0[i]/q[i]) for i in train}
 assert {str(i):v for i,v in importance.items()}==p['importance_weights'] and min(importance.values())==p['importance_min'] and max(importance.values())==p['importance_max']
 riskpath=ROOT/p['risk_reference_path'];assert sha(riskpath.read_bytes())==p['risk_reference_sha256']
 assert sum(q[i]*(p0[i]/q[i]) for i in train)==1


 dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)}
 fresh=mod('fresh_verify146','scripts/evaluate-future-attacks-v113.py');fr,rr,fv,ft,fs=fresh.prepare()
 assert {rows[i]['split_group'] for i in train}.isdisjoint({rows[i]['split_group'] for i in val}|{r['split_group'] for r in fr})
 fit=mod('fit_verify146','scripts/fit-source-repeat-subset-v124.py');stats=mod('stats_verify146','scripts/train-vocal-expansion-v128.py').summary
 replays=short=cold_replays=0;verified=[]
 assert sha((ROOT/'training/reports/work-contour-v139-context-coverage.json').read_bytes())==p['context_audit_sha256']
 assert sha((ROOT/'training/reports/work-contour-v139-cold-protocol.json').read_bytes())==p['cold_protocol_sha256']
 for arm in r['results']:
  seed=arm['seed'];control=next(a for a in ref['results'] if a['seed']==seed and a['variant']=='wide')
  initial=load_file(str(ROOT/f'training/research-archives/relative-code-v136/initial-seed{seed}.safetensors'))
  assert sha(save(initial))==arm['initial_state_sha256']==control['initial_state_sha256']
  rare_wait=independent_rare_batches(silence,seed+900000);rare_duration=independent_rare_batches(changed,seed+1000000);control_digest=hashlib.sha256();retained_digest=hashlib.sha256();work_counts=Counter();domain_counts=Counter();transition_counts=Counter();importance_sum=0.
  common=list(zip(full_batches(old,seed,512,32),full_batches(horn,seed+100000,512,32),full_batches(new,seed+200000,512,32),full_batches(pool,seed+300000,512,16)))
  supp=list(full_batches(vocals,seed+400000,512,16));digest=hashlib.sha256();cdigest=hashlib.sha256();input_digest=hashlib.sha256();checkpoints={};requests=independent_requests(seed+800000,512);achieved=Counter();requested=Counter()
  for step in range(513):
   if step in (0,256,512):
    point=next(q for q in arm['curve'] if q['updates']==step);cpcontrol=next(q for q in control['curve'] if q['updates']==step)
    assert point['schedule_sha256']==digest.hexdigest()
    assert point['control_schedule_sha256']==control_digest.hexdigest()==cpcontrol['schedule_sha256'] and point['control_common_schedule_sha256']==cdigest.hexdigest()==cpcontrol['common_schedule_sha256']
    assert point['retained_schedule_sha256']==retained_digest.hexdigest()
    assert point['work_exposures']==dict(work_counts) and point['domain_exposures']==dict(domain_counts) and point['transition_exposures']==dict(transition_counts)
    matched_point=next(q for a in matched['results'] if a['seed']==seed for q in a['curve'] if q['updates']==step)
    assert point['input_schedule_sha256']==input_digest.hexdigest()
    assert point['schedule_sha256']==matched_point['schedule_sha256'] and point['input_schedule_sha256']==matched_point['input_schedule_sha256'] and point['requested_context_lengths']==matched_point['requested_context_lengths']
    assert point['importance_weight_sum']==importance_sum
    assert point['achieved_context_lengths']=={str(k):v for k,v in achieved.items()} and point['requested_context_lengths']=={str(k):v for k,v in requested.items()}
    path=ROOT/point['weight_path'];assert sha(path.read_bytes())==point['weight_sha256']
    with safe_open(str(path),framework='pt',device='cpu') as f:assert f.metadata()==dict(architecture='relative-code-v136',encoding='wide',training='importance-replay-v146')
    weights=load_file(str(path));model=RelativePitchCodeModel(len(nd),len(nw),'wide');model.load_state_dict(weights);model.eval()
    frozen=[name for name,_ in model.named_parameters() if not name.startswith('memory_')];assert frozen==p['frozen_parameter_names']
    for name in frozen:assert torch.equal(initial[name],weights[name])
    assert sum(q.numel() for q in model.parameters())==arm['parameters']==210880
    assert sum(q.numel() for name,q in model.named_parameters() if name.startswith('memory_'))==arm['trainable_parameters']
    raw=gzip.decompress((ROOT/point['resume_archive']).read_bytes());assert sha(raw)==point['resume_uncompressed_sha256'];cp=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False);checkpoints[step]=cp
    assert cp['seed']==seed and cp['updates']==step and cp['protocol']==p and equal(cp['model'],weights)
    assert all(int(v['step'])==step for v in cp['optimizer']['state'].values())
    if step==0:assert not cp['optimizer']['state'] and equal(weights,initial)
    for ids,key in [(pool,'pool'),(long,'purcell_long')]:assert fit.subset_metrics(model,rows,ids,views,dv,wv)==point[key]
    for ids,key in [(val,'old_validation')]+([(remaining,'old_train_remainder'),(horn,'horn_train'),(new,'complete_train'),(vocals,'purcell')] if step==512 else []):assert evaluate(model,rows,ids,views,dv,wv)==point[key]
    assert evaluate(model,fr,list(range(len(fr))),fv,dv,wv)==point['reserved_source']
    assert stats(point['cases96'])==point['summary96'];slices=[dict(c,events=c['events'][:32],stopped=c['stopped'] if len(c['events'])<32 else None) for c in point['cases96']];assert stats(slices)==point['summary32']
    for k in (0,10,20):
     i=rr[k]['record_index'];out=rollout(model,fr[i],ft[i],fs[i],nd,nw,True,96);assert out['events']==point['cases96'][k]['events'] and out['stopped']==point['cases96'][k]['stopped'];replays+=1
     if step==512:
      out=rollout(model,fr[i],ft[i],fs[i],nd,nw,True,32);assert out['events']==slices[k]['events'] and out['stopped']==slices[k]['stopped'];short+=1
    assert stats(point['cold_cases96'])==point['cold_summary96']
    for pitch in (48,76,77,84):
     out=rollout(model,dict(observed=[dict(role='note',pitch=pitch,written_duration_quarters='1/2')]),[vector((4,4),'0')],dict(meter=(4,4),phase_quarters='0'),nd,nw,True,96);expected=next(q for q in point['cold_cases96'] if q['start_pitch']==pitch);assert out['events']==expected['events'] and out['stopped']==expected['stopped'];cold_replays+=1
    print('VERIFIED POINT',seed,step,flush=True)
   if step<512:
    (_,a),(_,b),(_,c),(_,d)=common[step];_,e=supp[step];background=a+b+c+d+e;ids=replace_independently(background,rare_wait[step],rare_duration[step],slots);control_digest.update(json.dumps(background,separators=(',',':')).encode()+b'\n');retained_digest.update(json.dumps([ids[i] for i in retained],separators=(',',':')).encode()+b'\n');work_counts.update(rows[i]['canonical_work'] for i in ids);domain_counts.update(rows[i].get('domain','UNSPECIFIED') for i in ids);transition_counts.update(positive_wait=sum(i in silence_set for i in ids),duration_changed=sum(i in changed_set for i in ids));importance_sum+=sum(importance[i] for i in ids);request=requests[step];digest.update(json.dumps(ids,separators=(',',':')).encode()+b'\n');cdigest.update(json.dumps(a+b+c+d,separators=(',',':')).encode()+b'\n');input_digest.update(json.dumps(list(zip(ids,request)),separators=(',',':')).encode()+b'\n');requested.update(request);achieved.update(min(len(rows[i]['observed']),length) for i,length in zip(ids,request))
  # Reconstruct freeze flags and optimizer membership; replay exact second half.
  model=RelativePitchCodeModel(len(nd),len(nw),'wide');model.load_state_dict(checkpoints[256]['model'])
  for name,q in model.named_parameters():q.requires_grad_(name.startswith('memory_'))
  params=[q for q in model.parameters() if q.requires_grad]
  opt=torch.optim.AdamW(params,lr=.001,weight_decay=.01);opt.load_state_dict(checkpoints[256]['optimizer']);torch.set_rng_state(checkpoints[256]['torch_rng'])
  assert len(opt.state)==len(params)
  for step in range(256,512):
   (_,a),(_,b),(_,c),(_,d)=common[step];_,e=supp[step];model.train();x,n,y,anchors=independent_suffix_batch(rows,replace_independently(a+b+c+d+e,rare_wait[step],rare_duration[step],slots),views,requests[step],dv,wv);heads=masked_heads(model,x,n,anchors,'relative');w=torch.tensor([importance[i] for i in replace_independently(a+b+c+d+e,rare_wait[step],rare_duration[step],slots)],dtype=x.dtype);loss=(w*sum(p['loss_weights'][k]*F.cross_entropy(h,y[:,k],reduction='none') for k,h in enumerate(heads))).mean();opt.zero_grad();loss.backward();assert all(q.grad is None for name,q in model.named_parameters() if name in frozen);torch.nn.utils.clip_grad_norm_(params,1);opt.step()
  assert equal(model.state_dict(),checkpoints[512]['model']) and equal(opt.state_dict(),checkpoints[512]['optimizer'])
  assert torch.equal(torch.get_rng_state(),checkpoints[512]['torch_rng'])
  for name in frozen:assert torch.equal(model.state_dict()[name],initial[name])
  verified.append(dict(seed=seed,all_frozen_tensors_exact=True,half_optimizer_replay_exact=True,trainable_parameters=arm['trainable_parameters']))
  print('EXACT HALF REPLAY',seed,256,flush=True)
 output=dict(all_checks_passed=True,training_sha256=sha(file.read_bytes()),results=verified,optimizer_updates_replayed=512,optimizer_updates_new_training=1024,native96_cold_replays=replays,native32_cold_replays=short,synthetic_single_note96_cold_replays=cold_replays,installed=False,scope='All archived models/counters/freeze flags/schedules checked, all final source metrics and selected cold decoder replays. Exact256->512optimizer replay both seeds; first256not replayed. Original v136/v140background source-ID controls checked,96retained source slots and all32repeat/Purcellslots exact. Rare pools independently selected from TRAINonly, rare shuffled-pass queues independently reconstructed. Changed event/work/domain exposures and all actual input hashes checked against v144control. TRAIN p0/q weights independently reconstructed using exact Fractions, normalized expectations and achieved importance sums checked. No source weight enters inference. Short request queue and suffix first-attack intervals independently reconstructed; source labels/anchors unchanged. No source future attached to changed generated pitches.')
 (ROOT/'training/reports/importance-replay-v146-verification.json').write_text(json.dumps(output,indent=2)+'\n')
if __name__=='__main__':main()
