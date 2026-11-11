#!/usr/bin/env python3
"""Cold checkpoint, schedule, TRAIN-only vocabulary and raw replay verification."""
import gzip,hashlib,importlib.util,io,json,sys
from pathlib import Path
from fractions import Fraction
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.register_written_attack import RegisterWrittenModel,rollout,evaluate
from training.fixed_size_batches import full_batches

def mod(n,p):
 s=importlib.util.spec_from_file_location(n,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);t=mod('t121','scripts/train-complete-expansion-v121.py');rows,old,horn,val,new,views,timings,states,roster,ds,ws,nd,nw,hashes=t.setup();file=ROOT/'training/reports/complete-expansion-v121-training.json';r=json.loads(file.read_text());assert r['complete'] and r['optimizer_updates']==2048;assert r['protocol']['source_hashes']==hashes;assert len(new)==4533
 assert nd==['UNKNOWN']+sorted(set(ds[1:])|{rows[i]['target']['written_duration_quarters'] for i in new},key=Fraction)
 assert nw==['UNKNOWN']+sorted(set(ws[1:])|{str(sum((Fraction(x['written_duration_quarters']) for x in rows[i]['target_intervening_timing']),Fraction(0))) for i in new},key=Fraction)
 for i in new:
  assert len(views[i])==len(rows[i]['observed'])
  assert all(v[-1]==(0. if e['pitch'] is None else e['pitch']/127.) for v,e in zip(views[i],rows[i]['observed']))
 dv={x:i for i,x in enumerate(nd)};wv={x:i for i,x in enumerate(nw)};f=mod('f121','scripts/evaluate-future-attacks-v113.py');fr,rr,fv,ft,fs=f.prepare();stats=mod('s121','scripts/train-source-transposition-v118.py').stats;verified=[]
 assert [(a['seed'],a['variant']) for a in r['results']]==[(s,v) for s in [17,29] for v in ['control','expanded']]
 for seed in [17,29]:
  a,b=[a for a in r['results'] if a['seed']==seed];assert a['initial_state_sha256']==b['initial_state_sha256'] and a['initial_validation']==b['initial_validation']
 for a in r['results']:
  seed=a['seed'];variant=a['variant'];raw=gzip.decompress((ROOT/a['resume_archive']).read_bytes());assert sha(raw)==a['resume_uncompressed_sha256'];cp=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False);assert cp['updates']==512 and cp['seed']==seed and cp['variant']==variant and cp['protocol']==r['protocol'];assert all(int(s['step'])==512 for s in cp['optimizer']['state'].values());p=ROOT/a['weight_path'];assert sha(p.read_bytes())==a['weight_sha256'];weights=load_file(str(p));assert all(torch.equal(v,cp['model'][k]) for k,v in weights.items());m=RegisterWrittenModel(len(nd),len(nw));m.load_state_dict(weights);m.eval();assert sum(x.numel() for x in m.parameters())==a['parameters'];digest=hashlib.sha256()
  for (_,x),(_,y),(_,z) in zip(full_batches(old,seed,512,48),full_batches(horn,seed+100000,512,48),full_batches(new if variant=='expanded' else old+horn,seed+200000,512,32)):
   assert len(x+y+z)==128;digest.update(json.dumps(x+y+z,separators=(',',':')).encode()+b'\n')
  assert digest.hexdigest()==a['schedule_sha256']
  for k,item in enumerate(rr):
   i=item['record_index'];out=rollout(m,fr[i],ft[i],fs[i],nd,nw,True,96);assert out['events']==a['cases96'][k]['events'] and out['stopped']==a['cases96'][k]['stopped']
   if k in [0,10,20]:
    short=rollout(m,fr[i],ft[i],fs[i],nd,nw,True,32);assert short['events']==out['events'][:32]
  for k in [0,10,20]:
   i=roster[k];out=rollout(m,rows[i],timings[i],states[i],nd,nw,True,96);assert out['events']==a['old_cases96'][k]['events'] and out['stopped']==a['old_cases96'][k]['stopped']
  for result,expected in [(evaluate(m,rows,val,views,dv,wv),a['validation']),(evaluate(m,fr,list(range(len(fr))),fv,dv,wv),a['reserved_source'])]:
   assert result['per_work']==expected['per_work'];assert all(abs(result[k]-expected[k])<1e-6 for k in result if k!='per_work')
  assert stats(a['cases96'])==a['summary96'];verified.append(dict(seed=seed,variant=variant,reserved96_cold_replays=30,native32_replays=3,old96_cold_replays=3));print('VERIFIED',seed,variant,flush=True)
 out=dict(all_checks_passed=True,training_report_sha256=sha(file.read_bytes()),results=verified,train_candidate_positions=4533,optimizer_updates_verified=2048,tests_are_not_musicality=True,installed=False)
 (ROOT/'training/reports/complete-expansion-v121-verification.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
