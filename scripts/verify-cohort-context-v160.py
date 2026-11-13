#!/usr/bin/env python3
"""Independent carried-tail sampler and source labels for resumed optimizer proof."""
import gzip,hashlib,io,json,random,sys
from collections import deque,Counter
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.research_source_context_data import prepare,module
from training.causal_source_sequence import CausalSourceSequenceModel,source_query_loss
from training.causal_pitch_class_sequence import CausalPitchClassSequenceModel
from training.genuine_context_suffix import half_short_requests,suffix_batch
from training.register_written_attack import batch,rollout
from training.observed_meter import vector

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def draws(ids,seed,n):
 rng=random.Random(seed);pending=deque();result=[]
 for _ in range(768):
  while len(pending)<n:order=list(ids);rng.shuffle(order);pending.extend(order)
  result.append([pending.popleft() for _ in range(n)])
 return result

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);rp=ROOT/'training/reports/cohort-context-v160-training.json';report=json.loads(rp.read_text());assert report['complete'];pp=ROOT/'training/reports/cohort-context-v160-protocol.json';assert sha(pp)==report['protocol_sha256'];p=json.loads(pp.read_text());rows,views,co,nd,nw,hashes,source_hash=prepare();assert hashes==p['source_hashes'] and source_hash==p['source_candidate_sha256'];assert nd==p['durations'] and nw==p['waits'];dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)};independent=module('labels_verify159','scripts/verify-source-interior-v157.py').independent_labels;fr,rr,_,ft,fs=module('fresh_verify159','scripts/evaluate-future-attacks-v113.py').prepare();results=[]
 for r in report['results']:
  arm,seed=r['arm'],r['seed'];parent=next(x for x in p['parents'] if x['arm']==arm and x['seed']==seed);assert sha(ROOT/parent['report_path'])==parent['report_sha256'];streams=[draws(co[name],seed+offset,n) for name,offset,n in [('old',0,32),('horn',100000,32),('complete',200000,16),('added',500000,16),('repeat',300000,16),('purcell',400000,16)]];short=draws([1,2,4,8,16,32],seed+800000,64);legacy_schedule=[dict(ids=sum((s[t] for s in streams),[]),requests=half_short_requests(short[t])) for t in range(768)];schedule=[]
  for step,e in enumerate(legacy_schedule):
   q=list(e['requests'])
   if arm=='balanced' and step>=512:
    for j in range(8):q[72+j]=e['requests'][80+j];q[80+j]=e['requests'][72+j]
   assert sorted(q)==sorted(e['requests']);assert all(q[j]==e['requests'][j] for j in range(128) if j<72 or j>=88);schedule.append(dict(ids=list(e['ids']),requests=q))
  digest=hashlib.sha256();control_digest=hashlib.sha256();requested={k:Counter() for k in ['old','horn','complete','added','repeat','purcell']};actual={k:Counter() for k in requested}
  checkpoints={c['updates']:c for c in r['checkpoints']};cp=checkpoints[640];assert sha(ROOT/cp['resume_archive'])==cp['resume_sha256'];saved=torch.load(io.BytesIO(gzip.decompress((ROOT/cp['resume_archive']).read_bytes())),weights_only=False);assert saved['updates']==640 and saved['protocol_sha256']==report['protocol_sha256'];model=CausalSourceSequenceModel(len(nd),len(nw));model.load_state_dict(saved['model'])
  for name,param in model.named_parameters():param.requires_grad_(name.startswith('memory_'))
  opt=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=.001,weight_decay=.01);opt.load_state_dict(saved['optimizer']);assert all(int(s['step'])==640 for s in opt.state_dict()['state'].values());torch.set_rng_state(saved['torch_rng']);queries=saved['interior_queries_available']
  for step,entry in enumerate(schedule):
   digest.update(json.dumps(entry,separators=(',',':')).encode()+b'\n');control_digest.update(json.dumps(legacy_schedule[step],separators=(',',':')).encode()+b'\n')
   if step>=512:
    for name,a,b in [('old',0,32),('horn',32,64),('complete',64,80),('added',80,96),('repeat',96,112),('purcell',112,128)]:
     requested[name].update(entry['requests'][a:b]);actual[name].update(min(len(rows[i]['observed']),q) for i,q in zip(entry['ids'][a:b],entry['requests'][a:b]))
   if step+1==512:assert digest.hexdigest()==parent['parent_checkpoint']['schedule_sha256']
   if step+1==640:assert digest.hexdigest()==cp['schedule_sha256']
   if step<640:continue
   ids,requests=entry['ids'],entry['requests'];x,n,y,anchor=suffix_batch(rows,ids,views,requests,dv,wv);tokens=[rows[i]['observed'][-q:] for i,q in zip(ids,requests)];labels=independent(tokens,dv,wv);queries+=int((labels[:,:,0]>=0).sum());model.train();loss=source_query_loss(model.sequence_logits(x,n),x,n,y,labels,True);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad],1);opt.step()
  end=checkpoints[768];assert digest.hexdigest()==end['schedule_sha256'];assert control_digest.hexdigest()==end['control_schedule_sha256'];assert {k:{str(q):n for q,n in v.items()} for k,v in requested.items()}==r['requested_by_cohort'];assert {k:{str(q):n for q,n in v.items()} for k,v in actual.items()}==r['actual_by_cohort'];assert queries==end['interior_queries_available'];weights=ROOT/end['weight_path'];assert sha(weights)==end['weight_sha256'];expected=load_file(str(weights));assert all(torch.equal(v,expected[k]) for k,v in model.state_dict().items());assert sha(ROOT/end['resume_archive'])==end['resume_sha256'];final=torch.load(io.BytesIO(gzip.decompress((ROOT/end['resume_archive']).read_bytes())),weights_only=False)
  for key,value in opt.state_dict()['state'].items():
   assert int(value['step'])==768
   for field,v in value.items():assert torch.equal(v,final['optimizer']['state'][key][field]) if torch.is_tensor(v) else v==final['optimizer']['state'][key][field]
  model.eval()
  for k in [0,29]:
   i=rr[k]['record_index'];out=rollout(model,fr[i],ft[i],fs[i],nd,nw,True,96);assert out['events']==r['cases96'][k]['events'] and out['stopped']==r['cases96'][k]['stopped']
  for k in [0,len(r['cold_cases96'])-1]:
   c=r['cold_cases96'][k];pitch=c['start_pitch'];out=rollout(model,dict(observed=[dict(role='note',pitch=pitch,written_duration_quarters='1/2')]),[vector((4,4),'0')],dict(meter=(4,4),phase_quarters='0'),nd,nw,True,96);assert out['events']==c['events'] and out['stopped']==c['stopped']
  # Recompute TRAIN subset records via ordinary batch, independent of trainer's suffix64 wrapper.
  for curve in r['source_curves']:
   probe=CausalSourceSequenceModel(len(nd),len(nw));probe.load_state_dict(load_file(str(ROOT/checkpoints[curve['updates']]['weight_path'])));probe.eval()
   for cohort in ['old_repeat_tail','purcell_long']:
    refs=curve[cohort]['records'];pred=[]
    with torch.no_grad():
     from training.relative_written_attack import masked_heads
     for start in range(0,len(refs),128):
      chunk=refs[start:start+128];ids=[x['index'] for x in chunk];x,n,y,a=batch(rows,ids,views,dv,wv);heads=masked_heads(probe,x,n,a,'relative');modes=torch.stack([h.argmax(-1) for h in heads],-1).tolist();assert y.tolist()==[c['target'] for c in chunk];pred.extend(modes)
    assert pred==[x['predicted'] for x in refs]
  results.append(dict(arm=arm,seed=seed,optimizer_updates_replayed=128,model_and_optimizer_bit_exact=True,optimizer_step_640_to768_verified=True,carried_tail_schedule_0to768_verified=True,raw96_replays=4,source_curve_records_verified=3*(141+6),requested_and_actual_cohort_exposures_verified=True));print('VERIFIED',arm,seed,flush=True)
 (ROOT/'training/reports/cohort-context-v160-verification.json').write_text(json.dumps(dict(results=results,optimizer_updates_replayed=512,raw96_replays=16,source_curve_records_verified=1764,installed=False),indent=2)+'\n')
if __name__=='__main__':main()
