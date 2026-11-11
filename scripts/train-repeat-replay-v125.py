#!/usr/bin/env python3
"""Matched full-core genuine-source repeat-context replay with shared normal replay."""
import gzip,hashlib,importlib.util,io,json,sys,time
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.expanded_timing_heads import expand_model
from training.source_motion_categories import observed_motion
from training.register_written_attack import batch,evaluate,rollout
from training.relative_written_attack import masked_heads
from training.fixed_size_batches import full_batches

def sha(b):return hashlib.sha256(b).hexdigest()
def mod(n,p):
 s=importlib.util.spec_from_file_location(n,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def setup():return mod('setup125','scripts/train-complete-expansion-v121.py').setup()
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);rows,old,horn,val,new,views,timings,states,roster,ds,ws,nd,nw,hashes=setup();pool=[i for i in old if observed_motion(rows[i]['observed'])['equal_attacks']>=3];assert len(pool)==141;remainder=[i for i in old if i not in set(pool)];fit=mod('fitmetrics125','scripts/fit-source-repeat-subset-v124.py');previous=json.loads((ROOT/'training/reports/horn-expansion-v106-training.json').read_text());parents=[a for a in previous['results'] if a['variant']=='expanded'];dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)};archive=ROOT/'training/research-archives/repeat-replay-v125';archive.mkdir(exist_ok=False);protocol=dict(experiment='v125 matched actual source repeat-tail replay with shared full-cohort replay',seeds=[17,29],variants=['uniform_old','repeat_tail'],pool_indices=pool,pool_size=141,pool_repeat=70,pool_exit=71,updates=512,checkpoints=[0,256,512],batch_size=128,durations=nd,waits=nw,previous_durations=ds,previous_waits=ws,source_hashes=hashes,sampling='Common32old+32horn+32complete candidate positions per batch; final32 uniform old TRAIN/control or uniform141old actual3-equal-tail positions/repeat_tail. Both arms have64old+32horn+32complete, not work-balanced. Full shuffled traversals with carried tails; source seeds seed,seed+100000,seed+200000; supplement seed+300000. No separate repeat/exit quota.',initialization='Both arms same v106expanded final512 parents, semantic TRAIN-only timing expansion identical to v121. Never start from the subset-fit weights.',parents=[dict(seed=a['seed'],**{k:a['learning_curve'][-1][k] for k in ['weight_path','weight_sha256']}) for a in parents],optimizer='Fresh AdamW lr.001 decay.01 clip1, full core; pitch CE+.3each other head CE; no special penalty/gate/class weights.',decoder='Original raw full pitch argmax, original physical-MIDI mask. No grouped selection, forced exit, run cap, source retrieval, END or reranking.',evaluation='Both seeds/all fixed milestones; TRAIN pool/remainder/horn/new and old validation; v112 reused30prefix32/96regression. No Boismortier Op40 outputs. No musicality/latency certification or checkpoint promotion.',motivation='v123source-fit exit failure and v124fit capability with severe nonpool forgetting. This tests fixed shared normal replay with full-core exposure change; historical v18unlikelihood/v22frozen gate not reused.',installed=False)
 (ROOT/'training/reports/repeat-replay-v125-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');fresh=mod('fresh125','scripts/evaluate-future-attacks-v113.py');fr,rr,fv,ft,fs=fresh.prepare();stats=mod('stats125','scripts/train-source-transposition-v118.py').stats;results=[];started=time.time()
 for parent in parents:
  seed=parent['seed'];point=parent['learning_curve'][-1];path=ROOT/point['weight_path'];assert sha(path.read_bytes())==point['weight_sha256'];initial=load_file(str(path));common=list(zip(full_batches(old,seed,512,32),full_batches(horn,seed+100000,512,32),full_batches(new,seed+200000,512,32)));baseline=None
  for variant in protocol['variants']:
   m=expand_model(initial,ds,ws,nd,nw);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01);supp=list(full_batches(old if variant=='uniform_old' else pool,seed+300000,512,32));digest=hashlib.sha256();common_digest=hashlib.sha256();curve=[];logs=[]
   for step in range(513):
    if step in protocol['checkpoints']:
     m.eval();weight=ROOT/f'training/weights/research/repeat-replay-v125-{variant}-seed{seed}-step{step}.safetensors';save_file(m.state_dict(),str(weight));buf=io.BytesIO();torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),seed=seed,variant=variant,updates=step,protocol=protocol),buf);resume=archive/f'{variant}-seed{seed}-step{step}-resume.pt.gz';resume.write_bytes(gzip.compress(buf.getvalue(),mtime=0))
     if step==0 and baseline is not None:metrics=baseline
     else:
      cases=[dict(roster_index=k,**rollout(m,fr[a['record_index']],ft[a['record_index']],fs[a['record_index']],nd,nw,True,96)) for k,a in enumerate(rr)];short=[dict(c,events=c['events'][:32],stopped=c['stopped'] if len(c['events'])<32 else None) for c in cases];metrics=dict(pool=fit.subset_metrics(m,rows,pool,views,dv,wv),old_train_remainder=evaluate(m,rows,remainder,views,dv,wv),horn_train=evaluate(m,rows,horn,views,dv,wv),complete_train=evaluate(m,rows,new,views,dv,wv),old_validation=evaluate(m,rows,val,views,dv,wv),reserved_source=evaluate(m,fr,list(range(len(fr))),fv,dv,wv),cases96=cases,summary96=stats(cases),summary32=stats(short))
      if step==0:baseline=metrics
     curve.append(dict(updates=step,**metrics,weight_path=str(weight.relative_to(ROOT)),weight_sha256=sha(weight.read_bytes()),resume_archive=str(resume.relative_to(ROOT)),resume_uncompressed_sha256=sha(buf.getvalue()),schedule_sha256=digest.hexdigest(),common_schedule_sha256=common_digest.hexdigest()));print('POINT',seed,variant,step,metrics['pool']['confusion'],metrics['summary96'],flush=True)
    if step==512:break
    (_,a),(_,b),(_,c)=common[step];_,d=supp[step];ids=a+b+c+d;assert len(ids)==128;digest.update(json.dumps(ids,separators=(',',':')).encode()+b'\n');common_digest.update(json.dumps(a+b+c,separators=(',',':')).encode()+b'\n');m.train();x,n,y,anchor=batch(rows,ids,views,dv,wv);heads=masked_heads(m,x,n,anchor,'relative');loss=sum((1 if k==0 else .3)*F.cross_entropy(h,y[:,k]) for k,h in enumerate(heads));assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    if (step+1)%128==0:logs.append(dict(updates=step+1,loss=float(loss.detach())))
   results.append(dict(seed=seed,variant=variant,curve=curve,loss_logs=logs));(ROOT/'training/reports/repeat-replay-v125-training.json').write_text(json.dumps(dict(protocol=protocol,results=results,complete=len(results)==4,optimizer_updates=512*len(results),seconds=time.time()-started,installed=False,music_quality_verified=False,decision='RESEARCH_ONLY_NO_PROMOTION'),indent=2)+'\n')
if __name__=='__main__':main()
