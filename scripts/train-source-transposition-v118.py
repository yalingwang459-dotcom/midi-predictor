#!/usr/bin/env python3
"""Matched original-register versus TRAIN-source uniform-transposition augmentation."""
import gzip,hashlib,importlib.util,io,json,random,sys,time
from collections import Counter
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.source_transposition import transpose_batch
from training.register_written_attack import RegisterWrittenModel,batch,evaluate,rollout
from training.relative_written_attack import masked_heads
from training.fixed_size_batches import full_batches
from training.attack_rollout_diagnostics import diagnose

def sha(b):return hashlib.sha256(b).hexdigest()
def module(name,file):
 s=importlib.util.spec_from_file_location(name,ROOT/file);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def setup():return module('v106','scripts/train-horn-expansion-v106.py').setup()
def stats(cases):
 ds=[diagnose(c['events']) for c in cases];return dict(n=len(cases),same24=sum(d['longest_same_pitch_run']>=24 for d in ds),cycles=sum(any(p['maximum_full_repetitions']*p['period_attacks']>=24 for p in d['pitch_cycles']) for d in ds),bounds=sum(d['physical_midi_bound_attacks']>0 for d in ds),unknown_stops=sum(c['stopped'] is not None for c in cases),full96=sum(len(c['events'])==96 for c in cases))
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);_,_,rows,old,val,new,views,timings,states,roster,ds,ws,_=setup();prior=json.loads((ROOT/'training/reports/horn-expansion-v106-training.json').read_text());parents=[a for a in prior['results'] if a['variant']=='expanded'];dv={v:i for i,v in enumerate(ds)};wv={v:i for i,v in enumerate(ws)};train=old+new;pitchmin=127;pitchmax=0;repeat=Counter();exit=Counter()
 for i in train:
  row=rows[i];pitches=[t['pitch'] for t in row['observed'] if t['pitch'] is not None];pitchmin=min(pitchmin,*pitches,row['target']['pitch']);pitchmax=max(pitchmax,*pitches,row['target']['pitch']);run=0
  for p in reversed(pitches):
   if p!=pitches[-1]:break
   run+=1
  repeat[run]+=1;exit[run]+=row['target']['pitch']!=pitches[-1]
 assert pitchmin>=5 and pitchmax<=122 and len(train)==17400;runfolder=ROOT/'training/research-archives/source-transposition-v118';runfolder.mkdir(exist_ok=False);protocol=dict(experiment='v118 matched TRAIN-only uniform chromatic source-context augmentation vs original register',seeds=[17,29],variants=['original','transposed'],offsets=list(range(-5,6)),source_training_pitch_range=[pitchmin,pitchmax],parameters=29675,base_protocol=prior['protocol'],added_updates_per_arm=512,checkpoints=[0,512],optimizer='Fresh AdamW lr.001 weightdecay.01 clip1both arms',sampling='Same128note-target positions each step(64old+64horn), source stream512..1024. Common random.Random(seed+118000)uniform offsets-5..5per exposure; original arm consumes same schedule but applies0. All offsets fit every observed/target TRAINpitch; no rejection, crop or wrap.',representation='Observed adjacent intervals/roles/durations/causal clock unchanged; shift observed register channel and physical anchor together. Relative pitch/duration/wait/role labels unchanged because entire observed music and true target move by same semitones. Padding/silence not transposed. This is an augmentation of the same source, not new independent works or invented quality labels.',decoder='Original29675parameter core only. No ENDhead, frequency correction, forced turn, repetition cap, sampling or retrieval. Raw argmax, original physical MIDIbound mask.',evaluation='Both seeds/fixed finals, old and v112reused regression; no augmented copy of heldout works used for training. Report source top1, same24,cycles, MIDIbounds and complete output together. No musicality/Mac latency certification.',rights=prior['protocol']['source_rights'],motivation='Observed-register v104documented narrow literal-register training without augmentation. This tests training-register generalization, distinct from v85octave relation description and earlier source-path retrieval. Repeats and all genuine source intervals preserved.',train_repeat_profile=[dict(observed_run=k,positions=repeat[k],actual_next_different_pitch=exit[k]) for k in sorted(repeat)],warm_starts=[dict(seed=a['seed'],**{k:a['learning_curve'][-1][k] for k in ['weight_path','weight_sha256']}) for a in parents],installed=False)
 (ROOT/'training/reports/source-transposition-v118-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');results=[];started=time.time()
 for parent in parents:
  seed=parent['seed'];point=parent['learning_curve'][-1];file=ROOT/point['weight_path'];assert sha(file.read_bytes())==point['weight_sha256'];initial=load_file(str(file));model=RegisterWrittenModel(len(ds),len(ws));model.load_state_dict(initial);va=evaluate(model,rows,val,views,dv,wv);assert all(va[k]==point['validation'][k] for k in va if k!='sum_head_nll') and abs(va['sum_head_nll']-point['validation']['sum_head_nll'])<1e-5
  for k in [0,10,20]:
   i=roster[k];actual=rollout(model,rows[i],timings[i],states[i],ds,ws,True);assert actual['events']==point['rollouts'][k]['events'] and actual['stopped']==point['rollouts'][k]['stopped']
  streams=list(zip(full_batches(old,seed,1024,64),full_batches(new,seed+100000,1024,64)));rng=random.Random(seed+118000);offsets=[[rng.choice(protocol['offsets']) for _ in range(128)] for _ in range(512)]
  for variant in ['original','transposed']:
   model=RegisterWrittenModel(len(ds),len(ws));model.load_state_dict(initial);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01);md=hashlib.sha256();sd=hashlib.sha256();od=hashlib.sha256();counts=Counter();logs=[]
   for stream_step,((_,a),(_,b)) in enumerate(streams,1):
    md.update(json.dumps(a,separators=(',',':')).encode()+b'\n');sd.update(json.dumps(b,separators=(',',':')).encode()+b'\n')
    if stream_step<=512:
     if stream_step==512:assert md.hexdigest()==point['main_schedule_sha256'] and sd.hexdigest()==point['supplement_schedule_sha256']
     continue
    step=stream_step-512;chosen=offsets[step-1];od.update(json.dumps(chosen,separators=(',',':')).encode()+b'\n');applied=chosen if variant=='transposed' else [0]*128;counts.update(applied);model.train();x,n,y,anchors=batch(rows,a+b,views,dv,wv);x,anchors=transpose_batch(x,anchors,applied);target_absolute=anchors+y[:,0]-127;assert ((target_absolute>=0)&(target_absolute<=127)).all();heads=masked_heads(model,x,n,anchors,'relative');loss=sum((1 if k==0 else .3)*F.cross_entropy(h,y[:,k]) for k,h in enumerate(heads));assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
    if step%128==0:logs.append(dict(updates=step,loss=float(loss.detach())));print(seed,variant,logs[-1],flush=True)
   va=evaluate(model,rows,val,views,dv,wv);cases=[dict(roster_index=k,**rollout(model,rows[i],timings[i],states[i],ds,ws,True)) for k,i in enumerate(roster)];file=ROOT/f'training/weights/research/source-transposition-v118-{variant}-seed{seed}-step512.safetensors';save_file(model.state_dict(),str(file));buf=io.BytesIO();torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),seed=seed,variant=variant,updates=512,protocol=protocol),buf);archive=runfolder/f'{variant}-seed{seed}-step512-resume.pt.gz';archive.write_bytes(gzip.compress(buf.getvalue(),mtime=0));result=dict(seed=seed,variant=variant,validation=va,rollouts=cases,summary=stats(cases),loss_logs=logs,applied_offset_counts=dict(counts),weight_path=str(file.relative_to(ROOT)),weight_sha256=sha(file.read_bytes()),resume_archive=str(archive.relative_to(ROOT)),resume_uncompressed_sha256=sha(buf.getvalue()),main_schedule_sha256=md.hexdigest(),supplement_schedule_sha256=sd.hexdigest(),offset_schedule_sha256=od.hexdigest());results.append(result);print('FINAL',seed,variant,va['pitch_accuracy'],result['summary'],flush=True);(ROOT/'training/reports/source-transposition-v118-training.json').write_text(json.dumps(dict(protocol=protocol,results=results,complete=len(results)==4,new_optimizer_updates=512*len(results),seconds=time.time()-started,music_quality_verified=False,installed=False,decision='RESEARCH_ONLY_NO_PROMOTION'),indent=2)+'\n')
 print('COMPLETE',flush=True)
if __name__=='__main__':main()
