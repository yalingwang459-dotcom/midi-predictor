#!/usr/bin/env python3
"""Matched full-core genuine-source repeat-context replay with shared normal replay."""
import gzip,hashlib,importlib.util,io,json,sys,time
from pathlib import Path
from fractions import Fraction
import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.expanded_timing_heads import expand_model
from training.source_motion_categories import observed_motion
from training.register_written_attack import batch,evaluate,rollout
from training.relative_written_attack import masked_heads
from training.fixed_size_batches import full_batches
from training.grace_notation import encode_written_events
from training.observed_meter import timing_trace
from training.adjacent_written_attack import adjacent_features
from training.attack_rollout_diagnostics import diagnose

def sha(b):return hashlib.sha256(b).hexdigest()
def mod(n,p):
 s=importlib.util.spec_from_file_location(n,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def setup():
 data=list(mod('setup128','scripts/train-complete-expansion-v121.py').setup());rows,old,horn,val,new,views,timings,states,roster,ds,ws,nd,nw,hashes=data
 file=ROOT/'training/research-archives/complete-vocal-v127/train-candidate-records.jsonl.gz';raw=gzip.decompress(file.read_bytes());report=json.loads((ROOT/'training/reports/complete-vocal-v127-sources.json').read_text());assert sha(raw)==report['source_record_sha256'];assert json.loads((ROOT/'training/reports/complete-vocal-v127-verification.json').read_text())['all_checks_passed'];fresh=[json.loads(line) for line in raw.splitlines()];assert len(fresh)==168;lines=json.loads((ROOT/'training/source-candidates/complete-vocal-v127/notation-lines.json').read_text())['lines'];cache={};start=len(rows)
 for row in fresh:
  key=row['source_line']
  if key not in cache:
   ts,tr=encode_written_events(lines[key]['resolved_events'],include_silence=True);tv,sv,_=timing_trace(ts,tr);cache[key]=ts,tv,sv
  ts,tv,sv=cache[key];previous=row['source_previous_event_index'];a=max(0,previous-63);assert ts[a:previous+1]==row['observed'] and ts[row['source_target_event_index']]==row['target'];views.append([x+y+[0. if t['pitch'] is None else t['pitch']/127.] for x,y,t in zip(adjacent_features(row['observed']),tv[a:previous+1],row['observed'])]);timings.append(tv[a:previous+1]);states.append(sv[previous]);rows.append(row)
 vocals=list(range(start,len(rows)));assert {rows[i]['canonical_work'] for i in vocals}.isdisjoint({rows[i]['canonical_work'] for i in old+horn+val+new});nd=['UNKNOWN']+sorted(set(nd[1:])|{rows[i]['target']['written_duration_quarters'] for i in vocals},key=Fraction);nw=['UNKNOWN']+sorted(set(nw[1:])|{str(sum((Fraction(t['written_duration_quarters']) for t in rows[i]['target_intervening_timing']),Fraction(0))) for i in vocals},key=Fraction);hashes=dict(hashes);hashes[str(file.relative_to(ROOT))]=sha(raw)
 return rows,old,horn,val,new,views,timings,states,roster,ds,ws,nd,nw,hashes,vocals

def summary(cases):
 m=mod('stats128','scripts/train-source-transposition-v118.py').stats(cases);m['directional24']=sum(diagnose(c['events'])['longest_stepwise_same_direction_notes']>=24 for c in cases);return m
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);rows,old,horn,val,new,views,timings,states,roster,ds,ws,nd,nw,hashes,vocals=setup();pool=[i for i in old if observed_motion(rows[i]['observed'])['equal_attacks']>=3];assert len(pool)==141;remainder=[i for i in old if i not in set(pool)];fit=mod('fitmetrics125','scripts/fit-source-repeat-subset-v124.py');previous=json.loads((ROOT/'training/reports/horn-expansion-v106-training.json').read_text());parents=[a for a in previous['results'] if a['variant']=='expanded'];dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)};archive=ROOT/'training/research-archives/vocal-expansion-v128';archive.mkdir(exist_ok=False);protocol=dict(experiment='v128 matched complete Purcell vocal source addition with normal and genuine-repeat replay',seeds=[17,29],variants=['existing_source','plus_purcell'],pool_indices=pool,purcell_indices=vocals,source_hashes=hashes,updates=512,checkpoints=[0,256,512],batch_size=128,durations=nd,waits=nw,previous_durations=ds,previous_waits=ws,sampling='Common32old+32horn+32complete+16old141repeat-tail; supplementary16uniform existing21933TRAIN/control or168complete Purcell positions/plus_purcell. Full shuffled traversal with carried tails, seeds seed/+100000/+200000/+300000/+400000. Equal total exposures, common112identical. New piece has12.5percent exposure, not a new independent work per row. No exit quota.',parents=[dict(seed=a['seed'],**{k:a['learning_curve'][-1][k] for k in ['weight_path','weight_sha256']}) for a in parents],initialization='Original v106expanded512parents, same TRAIN-only timing union in both arms; includes Purcell waits5and8, zero-init added semantic rows. No v124/v125fit weights.',optimizer='Fresh AdamW lr.001 decay.01 clip1; full original core, pitch CE+.3each other head CE. No special penalty, gate or class weights.',decoder='Original raw argmax, only physical MIDIbounds; no forced exit, cap, group selection, END, source retrieval or retries.',evaluation='All seeds/fixed0,256,512points. Genuine source pool exits/repeats, Purcell full-source fit and >=8source witnesses, normal TRAIN retention, old validation and reused v11230prefix32/96cases. Report same24, cycles, directional24,bounds,stops and coverage together. BoismortierOp40and other reserved families not trained. No musicality or Mac latency certification.',purcell_scope='One whole accompanied bass voice/one King Arthur family. Four >=8exits include only two uninterrupted8runs; continued repeats and long rests retained. No source16tail and no guarantee of first-decision generalization.',installed=False)
 (ROOT/'training/reports/vocal-expansion-v128-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');fresh=mod('fresh125','scripts/evaluate-future-attacks-v113.py');fr,rr,fv,ft,fs=fresh.prepare();stats=summary;results=[];started=time.time()
 for parent in parents:
  seed=parent['seed'];point=parent['learning_curve'][-1];path=ROOT/point['weight_path'];assert sha(path.read_bytes())==point['weight_sha256'];initial=load_file(str(path));common=list(zip(full_batches(old,seed,512,32),full_batches(horn,seed+100000,512,32),full_batches(new,seed+200000,512,32),full_batches(pool,seed+300000,512,16)));baseline=None
  for variant in protocol['variants']:
   m=expand_model(initial,ds,ws,nd,nw);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01);supp=list(full_batches(old+horn+new if variant=='existing_source' else vocals,seed+400000,512,16));digest=hashlib.sha256();common_digest=hashlib.sha256();curve=[];logs=[]
   for step in range(513):
    if step in protocol['checkpoints']:
     m.eval();weight=ROOT/f'training/weights/research/vocal-expansion-v128-{variant}-seed{seed}-step{step}.safetensors';save_file(m.state_dict(),str(weight));buf=io.BytesIO();torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),seed=seed,variant=variant,updates=step,protocol=protocol),buf);resume=archive/f'{variant}-seed{seed}-step{step}-resume.pt.gz';resume.write_bytes(gzip.compress(buf.getvalue(),mtime=0))
     if step==0 and baseline is not None:metrics=baseline
     else:
      cases=[dict(roster_index=k,**rollout(m,fr[a['record_index']],ft[a['record_index']],fs[a['record_index']],nd,nw,True,96)) for k,a in enumerate(rr)];short=[dict(c,events=c['events'][:32],stopped=c['stopped'] if len(c['events'])<32 else None) for c in cases];metrics=dict(purcell=evaluate(m,rows,vocals,views,dv,wv),purcell_long=fit.subset_metrics(m,rows,[i for i in vocals if observed_motion(rows[i]['observed'])['equal_attacks']>=8],views,dv,wv),pool=fit.subset_metrics(m,rows,pool,views,dv,wv),old_train_remainder=evaluate(m,rows,remainder,views,dv,wv),horn_train=evaluate(m,rows,horn,views,dv,wv),complete_train=evaluate(m,rows,new,views,dv,wv),old_validation=evaluate(m,rows,val,views,dv,wv),reserved_source=evaluate(m,fr,list(range(len(fr))),fv,dv,wv),cases96=cases,summary96=stats(cases),summary32=stats(short))
      if step==0:baseline=metrics
     curve.append(dict(updates=step,**metrics,weight_path=str(weight.relative_to(ROOT)),weight_sha256=sha(weight.read_bytes()),resume_archive=str(resume.relative_to(ROOT)),resume_uncompressed_sha256=sha(buf.getvalue()),schedule_sha256=digest.hexdigest(),common_schedule_sha256=common_digest.hexdigest()));print('POINT',seed,variant,step,metrics['pool']['confusion'],metrics['summary96'],flush=True)
    if step==512:break
    (_,a),(_,b),(_,c),(_,d)=common[step];_,e=supp[step];ids=a+b+c+d+e;assert len(ids)==128;digest.update(json.dumps(ids,separators=(',',':')).encode()+b'\n');common_digest.update(json.dumps(a+b+c+d,separators=(',',':')).encode()+b'\n');m.train();x,n,y,anchor=batch(rows,ids,views,dv,wv);heads=masked_heads(m,x,n,anchor,'relative');loss=sum((1 if k==0 else .3)*F.cross_entropy(h,y[:,k]) for k,h in enumerate(heads));assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    if (step+1)%128==0:logs.append(dict(updates=step+1,loss=float(loss.detach())))
   results.append(dict(seed=seed,variant=variant,curve=curve,loss_logs=logs));(ROOT/'training/reports/vocal-expansion-v128-training.json').write_text(json.dumps(dict(protocol=protocol,results=results,complete=len(results)==4,optimizer_updates=512*len(results),seconds=time.time()-started,installed=False,music_quality_verified=False,decision='RESEARCH_ONLY_NO_PROMOTION'),indent=2)+'\n')
if __name__=='__main__':main()
