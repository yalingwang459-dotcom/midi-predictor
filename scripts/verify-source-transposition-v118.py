#!/usr/bin/env python3
"""Cold saved-core/optimizer/schedule and independently reconstructed transposition checks."""
import gzip,hashlib,importlib.util,io,json,random,sys
from collections import Counter
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.register_written_attack import RegisterWrittenModel,batch,evaluate,rollout
from training.source_transposition import transpose_batch
from training.fixed_size_batches import full_batches
from training.relative_written_attack import masked_heads

def sha(b):return hashlib.sha256(b).hexdigest()
def module(name,file):
 s=importlib.util.spec_from_file_location(name,ROOT/file);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);train=module('train118','scripts/train-source-transposition-v118.py');_,_,rows,old,val,new,views,timings,states,roster,ds,ws,_=train.setup();rf=ROOT/'training/reports/source-transposition-v118-training.json';r=json.loads(rf.read_text());assert r['complete'] and r['new_optimizer_updates']==2048;dv={v:i for i,v in enumerate(ds)};wv={v:i for i,v in enumerate(ws)};ids=old+new;assert set(ids).isdisjoint(val);checked=0
 for start in range(0,len(ids),128):
  chunk=ids[start:start+128];x,n,y,anchors=batch(rows,chunk,views,dv,wv);before=x.clone();zero,a0=transpose_batch(x,anchors,[0]*len(chunk));assert torch.equal(x,zero) and torch.equal(a0,anchors);offsets=[(i%11)-5 for i in chunk];moved,aa=transpose_batch(x,anchors,offsets);assert torch.equal(x,before) and torch.equal(moved[:,:,:8],x[:,:,:8]);assert torch.equal(aa,anchors+torch.tensor(offsets))
  for j,i in enumerate(chunk):
   for k,t in enumerate(rows[i]['observed']):
    expected=0. if t['pitch'] is None else (t['pitch']+offsets[j])/127.;assert abs(float(moved[j,k,8])-expected)<1e-7
   assert int(aa[j])+int(y[j,0])-127==rows[i]['target']['pitch']+offsets[j]
  checked+=len(chunk)
 expected={}
 for seed in [17,29]:
  md=hashlib.sha256();sd=hashlib.sha256();od=hashlib.sha256();rng=random.Random(seed+118000);counts=Counter()
  for (_,a),(_,b) in zip(full_batches(old,seed,1024,64),full_batches(new,seed+100000,1024,64)):
   md.update(json.dumps(a,separators=(',',':')).encode()+b'\n');sd.update(json.dumps(b,separators=(',',':')).encode()+b'\n')
  for _ in range(512):
   shifts=[rng.choice(list(range(-5,6))) for _ in range(128)];od.update(json.dumps(shifts,separators=(',',':')).encode()+b'\n');counts.update(shifts)
  expected[seed]=(md.hexdigest(),sd.hexdigest(),od.hexdigest(),{str(k):v for k,v in counts.items()})
 replays=[]
 for arm in r['results']:
  path=ROOT/arm['weight_path'];assert sha(path.read_bytes())==arm['weight_sha256'];weights=load_file(str(path));raw=gzip.decompress((ROOT/arm['resume_archive']).read_bytes());assert sha(raw)==arm['resume_uncompressed_sha256'];ck=torch.load(io.BytesIO(raw),weights_only=False,map_location='cpu');assert ck['seed']==arm['seed'] and ck['variant']==arm['variant'] and ck['updates']==512;assert all(torch.equal(v,weights[k]) for k,v in ck['model'].items());model=RegisterWrittenModel(len(ds),len(ws));model.load_state_dict(weights);assert sum(p.numel() for p in model.parameters())==29675;assert len(ck['optimizer']['state'])==len(list(model.parameters())) and all(int(a['step'])==512 for a in ck['optimizer']['state'].values());e=expected[arm['seed']];assert tuple(arm[k] for k in ['main_schedule_sha256','supplement_schedule_sha256','offset_schedule_sha256'])==e[:3];assert arm['applied_offset_counts']==(e[3] if arm['variant']=='transposed' else {'0':65536});assert evaluate(model,rows,val,views,dv,wv)==arm['validation'];assert train.stats(arm['rollouts'])==arm['summary']
  for k in [0,10,20]:
   i=roster[k];actual=rollout(model,rows[i],timings[i],states[i],ds,ws,True);assert all(actual[key]==arm['rollouts'][k][key] for key in actual);replays.append(dict(seed=arm['seed'],variant=arm['variant'],old_roster=k,exact=True))
 for seed in [17,29]:
  pair=[a for a in r['results'] if a['seed']==seed];assert all(pair[0][k]==pair[1][k] for k in ['main_schedule_sha256','supplement_schedule_sha256','offset_schedule_sha256'])
 fresh=module('fresh113','scripts/evaluate-future-attacks-v113.py');fr,froster,fv,ft,fs=fresh.prepare();rr=json.loads((ROOT/'training/reports/source-transposition-v118-regression.json').read_text());assert rr['training_report_sha256']==sha(rf.read_bytes());ep=ROOT/'training/reports/source-transposition-v118-evaluation-protocol.json';assert rr['evaluation_protocol_sha256']==sha(ep.read_bytes());assert json.loads(ep.read_text())['offsets']==rr['predeclared_offsets'];assert {rows[i]['canonical_work'] for i in ids}.isdisjoint(x['canonical_work'] for x in fr)
 for arm in rr['results']:
  trained=next(a for a in r['results'] if a['seed']==arm['seed'] and a['variant']==arm['variant']);model=RegisterWrittenModel(len(ds),len(ws));model.load_state_dict(load_file(str(ROOT/trained['weight_path'])));assert evaluate(model,fr,list(range(len(fr))),fv,dv,wv)==arm['source_metrics'];assert train.stats(arm['cases96'])==arm['summary96'] and train.stats(arm['cases32'])==arm['summary32'];model.eval()
  for k in [0,15,29]:
   i=froster[k]['record_index'];actual=rollout(model,fr[i],ft[i],fs[i],ds,ws,True,96);assert all(actual[key]==arm['cases96'][k][key] for key in actual);short=rollout(model,fr[i],ft[i],fs[i],ds,ws,True,32);assert all(short[key]==arm['cases32'][k][key] for key in short);replays.append(dict(seed=arm['seed'],variant=arm['variant'],reserved_roster=k,exact=True,short_exact=True))
  # Independent literal source/register/anchor shift, without augmentation helper.
  with torch.no_grad():
   for shift in rr['predeclared_offsets']:
    predictions=[]
    for at in range(0,len(fr),128):
     chunk=list(range(at,min(at+128,len(fr))));x,n,y,anchors=batch(fr,chunk,fv,dv,wv)
     for j,i in enumerate(chunk):
      for k,t in enumerate(fr[i]['observed']):
       if t['pitch'] is not None:x[j,k,8]=(t['pitch']+shift)/127.
     predictions.extend(masked_heads(model,x,n,anchors+shift,'relative')[0].argmax(-1).tolist())
    stored=next(s for s in arm['shifted_sources'] if s['shift']==shift);assert predictions==stored['modes']
 out=dict(all_checks_passed=True,train_transformed_positions_independently_verified=checked,zero_offset_identity_exact=True,all_schedules_weights_optimizer_counters_and_source_metrics_verified=True,shifted_source_modes_independently_verified=4*5*len(fr),raw_replays=replays,raw_replay_count=len(replays),additional_short_replays=12,installed=False);(ROOT/'training/reports/source-transposition-v118-verification.json').write_text(json.dumps(out,indent=2)+'\n');print('VERIFIED',checked,'raw',len(replays),'shifted',4*5*len(fr))
if __name__=='__main__':main()
