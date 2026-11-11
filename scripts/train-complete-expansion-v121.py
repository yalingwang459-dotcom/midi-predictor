#!/usr/bin/env python3
"""Frozen matched full-line TRAIN expansion, both seeds, no output repair."""
import gzip,hashlib,importlib.util,io,json,sys,time
from pathlib import Path
from fractions import Fraction
import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.expanded_timing_heads import expand_model
from training.grace_notation import encode_written_events
from training.observed_meter import timing_trace
from training.adjacent_written_attack import adjacent_features
from training.register_written_attack import batch,evaluate,rollout
from training.relative_written_attack import masked_heads
from training.fixed_size_batches import full_batches

def module(name,path):
 s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def sha(b):return hashlib.sha256(b).hexdigest()
def setup():
 base=module('base121','scripts/train-horn-expansion-v106.py');_,_,rows,old,val,horn,views,timings,states,roster,ds,ws,_=base.setup();start=len(rows);hashes={}
 for name in ['complete-lines-v119','barline-execution-v120','vocal-expansion-v120','vocal-expansion-v120-additional']:
  path=ROOT/'training/research-archives'/name/'train-candidate-records.jsonl.gz';raw=gzip.decompress(path.read_bytes());hashes[str(path.relative_to(ROOT))]=sha(raw);new=[json.loads(x) for x in raw.splitlines()];lines=json.loads((ROOT/'training/source-candidates'/name/'notation-lines.json').read_text())['lines'];cache={}
  for row in new:
   # Source line identifier is recorded directly by the causal row generator.
   key=row['source_line'];item=lines[key]
   if key not in cache:
    tokens,trace=encode_written_events(item['resolved_events'],include_silence=True);tv,sv,_=timing_trace(tokens,trace);cache[key]=tokens,tv,sv
   tokens,tv,sv=cache[key];previous=row['source_previous_event_index'];target=row['source_target_event_index'];a=max(0,previous-63);assert tokens[a:previous+1]==row['observed'] and tokens[target]==row['target'];views.append([x+y+[0. if t['pitch'] is None else t['pitch']/127.] for x,y,t in zip(adjacent_features(row['observed']),tv[a:previous+1],row['observed'])]);timings.append(tv[a:previous+1]);states.append(sv[previous]);rows.append(row)
 newids=list(range(start,len(rows)));assert len(newids)==4533
 assert {rows[i]['canonical_work'] for i in newids}.isdisjoint({rows[i]['canonical_work'] for i in old+horn+val})
 nd=['UNKNOWN']+sorted(set(ds[1:])|{rows[i]['target']['written_duration_quarters'] for i in newids},key=Fraction);nw=['UNKNOWN']+sorted(set(ws[1:])|{base.wait(rows[i]) for i in newids},key=Fraction)
 return rows,old,horn,val,newids,views,timings,states,roster,ds,ws,nd,nw,hashes

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);rows,old,horn,val,new,views,timings,states,roster,ds,ws,nd,nw,hashes=setup();prior=json.loads((ROOT/'training/reports/horn-expansion-v106-training.json').read_text());parents=[r for r in prior['results'] if r['variant']=='expanded'];archive=ROOT/'training/research-archives/complete-expansion-v121';archive.mkdir(exist_ok=False);protocol=dict(seeds=[17,29],variants=['control','expanded'],updates=512,checkpoints=[0,512],durations=nd,waits=nw,previous_durations=ds,previous_waits=ws,source_hashes=hashes,sampling='Common 48 old + 48 horn positions; supplement 32 existing old+horn/control or 32 complete-line candidates/expanded. Shuffled full traversal streams, seed offsets 0,100000,200000. 128 exposures/update. Expansion cohort grouped rows retains source frequency; not work-balanced.',new_rows=len(new),new_works=sorted({rows[i]['canonical_work'] for i in new}),optimizer='Fresh AdamW lr .001 decay .01 clip1; pitch CE + .3 other heads CE',timing='TRAIN-only union identical in both arms; semantic label row copy, zero-init added rows',decoder='Raw argmax, existing physical bounds only; no END, cap, resampling, reranking or retrieval',evaluation='All seeds/finals old21 and reused v11230 prefixes at 32/96 attacks. Source top1 and loops are regression, not musicality. Boismortier Op40 untouched.',installed=False)
 (ROOT/'training/reports/complete-expansion-v121-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)};fresh=module('fresh121','scripts/evaluate-future-attacks-v113.py');fr,rr,fv,ft,fs=fresh.prepare();stats=module('stats121','scripts/train-source-transposition-v118.py').stats;results=[];started=time.time()
 for parent in parents:
  seed=parent['seed'];point=parent['learning_curve'][-1];p=ROOT/point['weight_path'];assert sha(p.read_bytes())==point['weight_sha256'];initial=load_file(str(p));common=list(zip(full_batches(old,seed,512,48),full_batches(horn,seed+100000,512,48)))
  for variant in protocol['variants']:
   model=expand_model(initial,ds,ws,nd,nw);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01);initial_hash=sha(b''.join(t.numpy().tobytes() for t in model.state_dict().values()));before=evaluate(model,rows,val,views,dv,wv);supp=list(full_batches(new if variant=='expanded' else old+horn,seed+200000,512,32));digest=hashlib.sha256();logs=[]
   for step,(((_,a),(_,b)),(_,c)) in enumerate(zip(common,supp),1):
    ids=a+b+c;assert len(ids)==128;digest.update(json.dumps(ids,separators=(',',':')).encode()+b'\n');model.train();x,n,y,anchors=batch(rows,ids,views,dv,wv);heads=masked_heads(model,x,n,anchors,'relative');loss=sum((1 if k==0 else .3)*F.cross_entropy(h,y[:,k]) for k,h in enumerate(heads));assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
    if step%128==0:logs.append(dict(step=step,loss=float(loss.detach())));print(seed,variant,logs[-1],flush=True)
   model.eval();weight=ROOT/f'training/weights/research/complete-expansion-v121-{variant}-seed{seed}-step512.safetensors';save_file(model.state_dict(),str(weight));buf=io.BytesIO();torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),seed=seed,variant=variant,updates=512,protocol=protocol),buf);resume=archive/f'{variant}-seed{seed}-step512-resume.pt.gz';resume.write_bytes(gzip.compress(buf.getvalue(),mtime=0));oldcases=[dict(roster_index=k,**rollout(model,rows[i],timings[i],states[i],nd,nw,True,96)) for k,i in enumerate(roster)];cases=[dict(roster_index=k,**rollout(model,fr[a['record_index']],ft[a['record_index']],fs[a['record_index']],nd,nw,True,96)) for k,a in enumerate(rr)];short=[dict(c,events=c['events'][:32],stopped=c['stopped'] if len(c['events'])<32 else None) for c in cases];result=dict(seed=seed,variant=variant,initial_state_sha256=initial_hash,initial_validation=before,validation=evaluate(model,rows,val,views,dv,wv),reserved_source=evaluate(model,fr,list(range(len(fr))),fv,dv,wv),summary96=stats(cases),summary32=stats(short),old_summary96=stats(oldcases),cases96=cases,old_cases96=oldcases,loss_logs=logs,schedule_sha256=digest.hexdigest(),weight_path=str(weight.relative_to(ROOT)),weight_sha256=sha(weight.read_bytes()),resume_archive=str(resume.relative_to(ROOT)),resume_uncompressed_sha256=sha(buf.getvalue()),parameters=sum(t.numel() for t in model.parameters()));results.append(result);print('FINAL',seed,variant,result['summary96'],flush=True);(ROOT/'training/reports/complete-expansion-v121-training.json').write_text(json.dumps(dict(protocol=protocol,results=results,complete=len(results)==4,optimizer_updates=512*len(results),seconds=time.time()-started,music_quality_verified=False,installed=False),indent=2)+'\n')
if __name__=='__main__':main()
