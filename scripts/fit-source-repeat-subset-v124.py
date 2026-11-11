#!/usr/bin/env python3
"""TRAIN-only fitting capability control, not a general repetition-fix model."""
import gzip,hashlib,importlib.util,io,json,sys,time
from collections import Counter,defaultdict
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.register_written_attack import RegisterWrittenModel,batch,evaluate
from training.relative_written_attack import masked_heads
from training.source_motion_categories import observed_motion
from training.observed_input_aliases import input_bytes
from training.fixed_size_batches import full_batches

def sha(b):return hashlib.sha256(b).hexdigest()
def setup():
 s=importlib.util.spec_from_file_location('fit124base',ROOT/'scripts/train-complete-expansion-v121.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m.setup()
def subset_metrics(m,rows,ids,views,dv,wv):
 result=evaluate(m,rows,ids,views,dv,wv);details=[];conf=Counter()
 with torch.no_grad():
  for first in range(0,len(ids),128):
   selected=ids[first:first+128];x,n,y,a=batch(rows,selected,views,dv,wv);pred=masked_heads(m,x,n,a,'relative')[0].argmax(-1)-127
   for j,i in enumerate(selected):
    truth=rows[i]['target']['pitch']-rows[i]['observed'][-1]['pitch'];mode=int(pred[j]);label='repeat' if truth==0 else 'exit';decision='repeat' if mode==0 else 'exit';conf[label+' -> '+decision]+=1;details.append(dict(record_index=i,target_delta=truth,mode_delta=mode))
 return dict(source_metrics=result,confusion=dict(conf),details=details)
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);rows,old,horn,_,new,views,_,_,_,_,_,ds,ws,hashes=setup();pool=[i for i in old if observed_motion(rows[i]['observed'])['equal_attacks']>=3];remainder=[i for i in old if i not in set(pool)];labels=Counter('repeat' if rows[i]['target']['pitch']==rows[i]['observed'][-1]['pitch'] else 'exit' for i in pool);assert len(pool)==141 and labels==dict(repeat=70,exit=71);groups=defaultdict(list)
 for i in pool:groups[input_bytes(views[i])].append(i)
 classcounts={key:Counter(rows[i]['target']['pitch']-rows[i]['observed'][-1]['pitch'] for i in values) for key,values in groups.items()};assert not any(0 in c and len(c)>1 for c in classcounts.values());priorfile=ROOT/'training/reports/complete-expansion-v121-training.json';prior=json.loads(priorfile.read_text());parents=[a for a in prior['results'] if a['variant']=='expanded'];assert [a['seed'] for a in parents]==[17,29];archive=ROOT/'training/research-archives/source-repeat-fit-v124';archive.mkdir(exist_ok=False);raw=('\n'.join(json.dumps(dict(record_index=i,row=rows[i]),separators=(',',':')) for i in pool)+'\n').encode();(archive/'source-pool.jsonl.gz').write_bytes(gzip.compress(raw,mtime=0));protocol=dict(experiment='v124 source-subset fit capability, NOT general musicality or installed model',seeds=[17,29],parents=[{k:a[k] for k in ['seed','weight_path','weight_sha256']} for a in parents],parent_report_sha256=sha(priorfile.read_bytes()),source_hashes=hashes,pool_indices=pool,pool_uncompressed_sha256=sha(raw),pool_labels=dict(labels),pool_selection='All old TRAIN positions whose actually observed pitch tail has at least3equal attacks. No new source, test/validation row, source note rewrite, class quota or hard negative. Repeats retained.',distinct_inputs=len(groups),maximum_exact_pitch_correct=sum(max(c.values()) for c in classcounts.values()),updates=512,checkpoints=[0,128,512],batch_size=128,sampling='Uniform source-position full shuffled traversal with carried tails, random seed+124000, no separate repeat/exit weights.',optimizer='Fresh AdamW lr .001 decay .01 clip1, full original core; pitch CE + .3 each role/duration/wait CE; no gate/penalty/auxiliary objective.',durations=ds,waits=ws,scope='Optimization/fit diagnostic branching from the two audited v121expanded finals, not replacement of v106 matched generalization parents. Evaluate pool and unchanged old TRAIN remainder only. No validation/reserved scores or free-rollout claims.',decoder='Same full relative pitch argmax with physical MIDI mask; no run cap, forced exit, grouped selection, reranking, source retrieval or resampling.',production_eligible=False,installed=False)
 (ROOT/'training/reports/source-repeat-fit-v124-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');dv={v:i for i,v in enumerate(ds)};wv={v:i for i,v in enumerate(ws)};results=[];started=time.time()
 for parent in parents:
  seed=parent['seed'];p=ROOT/parent['weight_path'];assert sha(p.read_bytes())==parent['weight_sha256'];m=RegisterWrittenModel(len(ds),len(ws));m.load_state_dict(load_file(str(p)));opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01);curve=[];schedule=hashlib.sha256();logs=[]
  for step in range(513):
   if step in protocol['checkpoints']:
    m.eval();poolmetrics=subset_metrics(m,rows,pool,views,dv,wv);other=evaluate(m,rows,remainder,views,dv,wv);weight=ROOT/f'training/weights/research/source-repeat-fit-v124-seed{seed}-step{step}.safetensors';save_file(m.state_dict(),str(weight));buf=io.BytesIO();torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),seed=seed,updates=step,protocol=protocol),buf);resume=archive/f'seed{seed}-step{step}-resume.pt.gz';resume.write_bytes(gzip.compress(buf.getvalue(),mtime=0));curve.append(dict(updates=step,pool=poolmetrics,old_train_remainder=other,weight_path=str(weight.relative_to(ROOT)),weight_sha256=sha(weight.read_bytes()),resume_archive=str(resume.relative_to(ROOT)),resume_uncompressed_sha256=sha(buf.getvalue()),schedule_sha256=schedule.hexdigest()));print('POINT',seed,step,poolmetrics['confusion'],poolmetrics['source_metrics']['pitch_accuracy'],flush=True)
   if step==512:break
   if step==0:stream=iter(full_batches(pool,seed+124000,512,128))
   _,ids=next(stream);schedule.update(json.dumps(ids,separators=(',',':')).encode()+b'\n');m.train();x,n,y,a=batch(rows,ids,views,dv,wv);heads=masked_heads(m,x,n,a,'relative');loss=sum((1 if k==0 else .3)*F.cross_entropy(h,y[:,k]) for k,h in enumerate(heads));assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
   if (step+1)%128==0:logs.append(dict(updates=step+1,loss=float(loss.detach())))
  results.append(dict(seed=seed,curve=curve,loss_logs=logs,source_exposures=512*128));(ROOT/'training/reports/source-repeat-fit-v124-training.json').write_text(json.dumps(dict(protocol=protocol,results=results,complete=len(results)==2,optimizer_updates=512*len(results),seconds=time.time()-started,production_eligible=False,music_quality_verified=False,installed=False),indent=2)+'\n')
if __name__=='__main__':main()
