#!/usr/bin/env python3
"""Replay saved final optimizer halves and selected raw native/cold trajectories."""
import gzip,hashlib,importlib.util,json,sys
from fractions import Fraction as Q
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.causal_source_sequence import source_query_loss
from training.causal_pitch_class_sequence import CausalPitchClassSequenceModel
from training.genuine_context_suffix import suffix_batch,half_short_requests
from training.fixed_size_batches import full_batches
from training.relative_written_attack import masked_heads
from training.register_written_attack import rollout
from training.observed_meter import vector
from torch.nn import functional as F

def mod(n,p):
 s=importlib.util.spec_from_file_location(n,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def independent_labels(token_lists,dv,wv):
 labels=torch.full((len(token_lists),max(map(len,token_lists)),4),-100,dtype=torch.long)
 for row,tokens in enumerate(token_lists):
  for j,current in enumerate(tokens):
   if current['pitch'] is None:continue
   following=next((k for k in range(j+1,len(tokens)) if tokens[k]['pitch'] is not None),None)
   if following is None:continue
   target=tokens[following];gap=sum((Q(v['written_duration_quarters']) for v in tokens[j+1:following]),Q(0));d=dv.get(target['written_duration_quarters'],0);w=wv.get(str(gap),0)
   if d and w:labels[row,j]=torch.tensor([target['pitch']-current['pitch']+127,int(target['role']=='grace'),d,w])
 return labels

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);report=json.loads((ROOT/'training/reports/pitch-class-v158-training.json').read_text());assert report['complete'];protocol_path=ROOT/'training/reports/pitch-class-v158-protocol.json';assert hashlib.sha256(protocol_path.read_bytes()).hexdigest()==report['protocol_sha256'];p=json.loads(protocol_path.read_text());rows,old,horn,val,complete,views,_,_,_,_,_,_,_,hashes,purcell=mod('data_verify154','scripts/train-prefix-memory-v131.py').setup();assert hashes==p['source_hashes'];offset=len(rows)
 raw=(ROOT/'training/research-archives/source-contexts-v153/candidates.json.gz').read_bytes();assert hashlib.sha256(raw).hexdigest()==p['source_sha256']
 for item in json.loads(gzip.decompress(raw)):
  c=item['candidate'];events=c['contract']['raw_events']
  for r in c['contexts']:
   if r['target'] is None:continue
   x=r['input'];t=r['target'];g=c['contract']['groups'];k=r['current_group'];a=Q(g[k]['onset_quarters'])+Q(g[k]['written_durations'][0]);b=Q(g[k+1]['onset_quarters']);silence=[dict(role=e['kind'],pitch=None,written_duration_quarters=e['duration_quarters']) for e in events if e['kind'] in ('rest','skip','multirest') and a<=Q(e['onset_quarters'])<b and Q(e['duration_quarters'])>0];assert sum((Q(e['written_duration_quarters']) for e in silence),Q(0))==Q(t['wait_quarters']);rows.append(dict(canonical_work='BachJS:BWV1002',split_group=p['new_work'],observed=x['observed'],target=dict(role='note',pitch=t['pitch'],written_duration_quarters=t['written_duration_quarters']),target_intervening_timing=silence));views.append(x['features'])
 added=list(range(offset,len(rows)));assert len(added)==p['added_rows'];pool=json.loads((ROOT/'training/reports/prefix-memory-v131-training.json').read_text())['protocol']['pool_indices'];nd,nw=p['durations'],p['waits'];dv={x:i for i,x in enumerate(nd)};wv={x:i for i,x in enumerate(nw)};fr,rr,_,ft,fs=mod('fresh_verify154','scripts/evaluate-future-attacks-v113.py').prepare();results=[]
 for r in report['results']:
  seed=r['seed'];arm=r['arm'];checkpoint=r['checkpoints'][1];saved=torch.load(__import__('io').BytesIO(gzip.decompress((ROOT/checkpoint['resume_archive']).read_bytes())),weights_only=False);assert saved['updates']==128;model=CausalPitchClassSequenceModel(len(nd),len(nw),12);model.load_state_dict(saved['model'])
  for name,param in model.named_parameters():param.requires_grad_(name.startswith('memory_'))
  opt=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=.001,weight_decay=.01);opt.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['torch_rng']);common=[list(full_batches(ids,seed+o,256,n)) for ids,o,n in [(old,0,32),(horn,100000,32),(complete,200000,16),(pool,300000,16),(purcell,400000,16)]];extra=list(full_batches(complete if arm=='control' else added,seed+500000,256,16));short=list(full_batches([1,2,4,8,16,32],seed+800000,256,64));digest=hashlib.sha256();interior_count=0
  for step in range(256):
   a,b,c,d,e=[stream[step][1] for stream in common];ids=a+b+c+extra[step][1]+d+e;requests=half_short_requests(short[step][1]);digest.update(json.dumps(dict(ids=ids,requests=requests),separators=(',',':')).encode()+b'\n')
   tokens=[rows[i]['observed'][-q:] for i,q in zip(ids,requests)];interior=independent_labels(tokens,dv,wv);interior_count+=int((interior[:,:,0]>=0).sum())
   if step<128:continue
   model.train();x,n,y,anchor=suffix_batch(rows,ids,views,requests,dv,wv);logits=model.sequence_logits(x,n);loss=source_query_loss(logits,x,n,y,interior,arm=='source_interiors');opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad],1);opt.step()
  last=r['checkpoints'][-1];weights=ROOT/last['weight_path'];assert hashlib.sha256(weights.read_bytes()).hexdigest()==last['weight_sha256'];assert digest.hexdigest()==last['schedule_sha256'];assert interior_count==last['interior_queries_available'];assert last['interior_queries_used']==(interior_count if arm=='source_interiors' else 0);expected=load_file(str(weights));assert all(torch.equal(value,expected[k]) for k,value in model.state_dict().items());final=torch.load(__import__('io').BytesIO(gzip.decompress((ROOT/last['resume_archive']).read_bytes())),weights_only=False)
  for key,value in opt.state_dict()['state'].items():
   for field,v in value.items():assert torch.equal(v,final['optimizer']['state'][key][field]) if torch.is_tensor(v) else v==final['optimizer']['state'][key][field]
  model.eval()
  for k in [0,29]:
   source=rr[k]['record_index'];out=rollout(model,fr[source],ft[source],fs[source],nd,nw,True,96);assert out['events']==r['cases96'][k]['events'] and out['stopped']==r['cases96'][k]['stopped']
  for k in [0,len(r['cold_cases96'])-1]:
   reference=r['cold_cases96'][k];pitch=reference['start_pitch'];out=rollout(model,dict(observed=[dict(role='note',pitch=pitch,written_duration_quarters='1/2')]),[vector((4,4),'0')],dict(meter=(4,4),phase_quarters='0'),nd,nw,True,96);assert out['events']==reference['events'] and out['stopped']==reference['stopped']
  results.append(dict(seed=seed,arm=arm,optimizer_updates_replayed=128,model_and_optimizer_bit_exact=True,raw96_replays=4,independent_source_query_labels=interior_count));print('VERIFIED',seed,arm,flush=True)
 (ROOT/'training/reports/pitch-class-v158-verification.json').write_text(json.dumps(dict(results=results,optimizer_updates_replayed=256,raw96_replays=8,models_promoted=0,installed=False),indent=2)+'\n')
if __name__=='__main__':main()
