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
from training.source_pitch_ranking import source_pitch_rank_loss

def sha(b):return hashlib.sha256(b).hexdigest()
def mod(n,p):
 s=importlib.util.spec_from_file_location(n,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def setup():return mod('source_setup130','scripts/train-vocal-expansion-v128.py').setup()

def summary(cases):
 m=mod('stats128','scripts/train-source-transposition-v118.py').stats(cases);m['directional24']=sum(diagnose(c['events'])['longest_stepwise_same_direction_notes']>=24 for c in cases);return m
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);rows,old,horn,val,new,views,timings,states,roster,ds,ws,nd,nw,hashes,vocals=setup();pool=[i for i in old if observed_motion(rows[i]['observed'])['equal_attacks']>=3];assert len(pool)==141;remainder=[i for i in old if i not in set(pool)];fit=mod('fitmetrics125','scripts/fit-source-repeat-subset-v124.py');previous=json.loads((ROOT/'training/reports/horn-expansion-v106-training.json').read_text());parents=[a for a in previous['results'] if a['variant']=='expanded'];dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)};archive=ROOT/'training/research-archives/source-ranking-v130';archive.mkdir(exist_ok=False);control_file=ROOT/'training/reports/vocal-expansion-v128-training.json';control=json.loads(control_file.read_text());assert control['complete'];controls=[a for a in control['results'] if a['variant']=='plus_purcell'];assert [a['seed'] for a in controls]==[17,29];protocol=dict(experiment='v130 one-step genuine-source maximum-wrong pitch ranking auxiliary vs cached matched CE',seeds=[17,29],variants=['ce_cached','ce_rank'],updates=512,checkpoints=[0,256,512],batch_size=128,rank_coefficient=.2,rank_margin=.5,rank_loss='Mean softplus(.5+largest WRONG valid-pitch logit minus true next-source-pitch logit), added to unchanged four-head CE. Every actual source target, including repeats, receives symmetric supervision. No source/generated trajectory preference, cached negative or repeat threshold selects loss.',durations=nd,waits=nw,previous_durations=ds,previous_waits=ws,source_hashes=hashes,pool_indices=pool,purcell_indices=vocals,sampling=control['protocol']['sampling'],parents=control['protocol']['parents'],optimizer=control['protocol']['optimizer'],decoder=control['protocol']['decoder'],cached_control_report_sha256=sha(control_file.read_bytes()),control_scope='Reuse immutable v128plus_purcell CE controls at every0/256/512point; identical data, source schedules, parent, timing vocabulary, optimizer and base loss. Only two new ranking runs/1024updates, not four new runs. Cache verified before new outputs.',prior_art='v18source-exit unlikelihood and v22repeat calibration already tested; v32/v35ranked complete own-history source/generated24event trajectories with weak source-preferred proxy. This narrow one-step supervised classification comparison does not claim margins are new or prior failures irrelevant.',evaluation=control['protocol']['evaluation'],limitations='Single source next-pitch labels are not aesthetic judgments or all valid continuations. Ranking can overfit source, reduce entropy or worsen likelihood, legitimate repeats and raw loops. All seeds/milestones retained; no promotion by source fit.',installed=False)
 (ROOT/'training/reports/source-ranking-v130-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');fresh=mod('fresh125','scripts/evaluate-future-attacks-v113.py');fr,rr,fv,ft,fs=fresh.prepare();stats=summary;results=[];started=time.time()
 for parent in parents:
  seed=parent['seed'];point=parent['learning_curve'][-1];path=ROOT/point['weight_path'];assert sha(path.read_bytes())==point['weight_sha256'];initial=load_file(str(path));common=list(zip(full_batches(old,seed,512,32),full_batches(horn,seed+100000,512,32),full_batches(new,seed+200000,512,32),full_batches(pool,seed+300000,512,16)));baseline=None
  for variant in ['ce_rank']:
   m=expand_model(initial,ds,ws,nd,nw);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01);supp=list(full_batches(vocals,seed+400000,512,16));digest=hashlib.sha256();common_digest=hashlib.sha256();curve=[];logs=[]
   for step in range(513):
    if step in protocol['checkpoints']:
     m.eval();weight=ROOT/f'training/weights/research/source-ranking-v130-{variant}-seed{seed}-step{step}.safetensors';save_file(m.state_dict(),str(weight));buf=io.BytesIO();torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),seed=seed,variant=variant,updates=step,protocol=protocol),buf);resume=archive/f'{variant}-seed{seed}-step{step}-resume.pt.gz';resume.write_bytes(gzip.compress(buf.getvalue(),mtime=0))
     if step==0 and baseline is not None:metrics=baseline
     else:
      cases=[dict(roster_index=k,**rollout(m,fr[a['record_index']],ft[a['record_index']],fs[a['record_index']],nd,nw,True,96)) for k,a in enumerate(rr)];short=[dict(c,events=c['events'][:32],stopped=c['stopped'] if len(c['events'])<32 else None) for c in cases];metrics=dict(purcell=evaluate(m,rows,vocals,views,dv,wv),purcell_long=fit.subset_metrics(m,rows,[i for i in vocals if observed_motion(rows[i]['observed'])['equal_attacks']>=8],views,dv,wv),pool=fit.subset_metrics(m,rows,pool,views,dv,wv),old_train_remainder=evaluate(m,rows,remainder,views,dv,wv),horn_train=evaluate(m,rows,horn,views,dv,wv),complete_train=evaluate(m,rows,new,views,dv,wv),old_validation=evaluate(m,rows,val,views,dv,wv),reserved_source=evaluate(m,fr,list(range(len(fr))),fv,dv,wv),cases96=cases,summary96=stats(cases),summary32=stats(short))
      if step==0:baseline=metrics
     curve.append(dict(updates=step,**metrics,weight_path=str(weight.relative_to(ROOT)),weight_sha256=sha(weight.read_bytes()),resume_archive=str(resume.relative_to(ROOT)),resume_uncompressed_sha256=sha(buf.getvalue()),schedule_sha256=digest.hexdigest(),common_schedule_sha256=common_digest.hexdigest()));print('POINT',seed,variant,step,metrics['pool']['confusion'],metrics['summary96'],flush=True)
    if step==512:break
    (_,a),(_,b),(_,c),(_,d)=common[step];_,e=supp[step];ids=a+b+c+d+e;assert len(ids)==128;digest.update(json.dumps(ids,separators=(',',':')).encode()+b'\n');common_digest.update(json.dumps(a+b+c+d,separators=(',',':')).encode()+b'\n');m.train();x,n,y,anchor=batch(rows,ids,views,dv,wv);heads=masked_heads(m,x,n,anchor,'relative');base_loss=sum((1 if k==0 else .3)*F.cross_entropy(h,y[:,k]) for k,h in enumerate(heads));rank_loss=source_pitch_rank_loss(heads[0],y[:,0],protocol['rank_margin']);loss=base_loss+protocol['rank_coefficient']*rank_loss;assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    if (step+1)%128==0:logs.append(dict(updates=step+1,loss=float(loss.detach()),base_loss=float(base_loss.detach()),rank_loss=float(rank_loss.detach())))
   cached=next(a for a in controls if a['seed']==seed);assert all(x['schedule_sha256']==y['schedule_sha256'] and x['common_schedule_sha256']==y['common_schedule_sha256'] for x,y in zip(curve,cached['curve']));assert curve[0]['weight_sha256']==cached['curve'][0]['weight_sha256'];results.append(dict(seed=seed,variant='ce_cached',curve=cached['curve'],source_report=str(control_file.relative_to(ROOT)),source_variant='plus_purcell',new_optimizer_updates=0));results.append(dict(seed=seed,variant=variant,curve=curve,loss_logs=logs,new_optimizer_updates=512));(ROOT/'training/reports/source-ranking-v130-training.json').write_text(json.dumps(dict(protocol=protocol,results=results,complete=len(results)==4,optimizer_updates=sum(a['new_optimizer_updates'] for a in results),seconds=time.time()-started,installed=False,music_quality_verified=False,decision='RESEARCH_ONLY_NO_PROMOTION'),indent=2)+'\n')
if __name__=='__main__':main()
