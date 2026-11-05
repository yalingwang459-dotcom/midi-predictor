#!/usr/bin/env python3
"""Frozen matched from-scratch history ablation on six review work groups."""
import gzip,hashlib,json,math,random,sys,time
from pathlib import Path
from fractions import Fraction
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from training.written_attack_model import WrittenAttackModel,observed_features
ROOT=Path(__file__).resolve().parents[1]
VAL=['BachCPE:Wq132-H562','BachJS:BWV1006-family'];SEEDS=[17,29];EPOCHS=6;BATCH=128

def wait(row):return str(sum((Fraction(t['written_duration_quarters']) for t in row['target_intervening_timing']),Fraction(0)))
def batch(rows,ids,views,dv,wv):
 arrays=[views[i] for i in ids];lengths=torch.tensor([len(x) for x in arrays]);x=torch.zeros(len(ids),max(lengths),3);x[:,:,1]=5
 for i,v in enumerate(arrays):x[i,:len(v)]=torch.tensor(v)
 y=torch.tensor([[rows[i]['target']['pitch'],int(rows[i]['target']['role']=='grace'),dv.get(rows[i]['target']['written_duration_quarters'],0),wv.get(wait(rows[i]),0)] for i in ids])
 return x,lengths,y

def evaluate(m,rows,ids,views,dv,wv):
 m.eval();correct=[0]*4;total_loss=0.;joint=0;perwork={};repeat_base=0
 with torch.no_grad():
  for at in range(0,len(ids),BATCH):
   chunk=ids[at:at+BATCH];x,n,y=batch(rows,chunk,views,dv,wv);z=m(x,n);pred=torch.stack([a.argmax(-1) for a in z],-1);correct=[c+int((pred[:,i]==y[:,i]).sum()) for i,c in enumerate(correct)];joint+=int((pred==y).all(-1).sum());total_loss+=sum(float(F.cross_entropy(a,y[:,j],reduction='sum')) for j,a in enumerate(z))
   for k,index in enumerate(chunk):
    work=rows[index]['canonical_work'];v=perwork.setdefault(work,dict(n=0,pitch_correct=0));v['n']+=1;v['pitch_correct']+=int(pred[k,0]==y[k,0]);repeat_base+=int(rows[index]['observed'][-1]['pitch']==rows[index]['target']['pitch'])
 return dict(n=len(ids),pitch_accuracy=correct[0]/len(ids),role_accuracy=correct[1]/len(ids),duration_accuracy=correct[2]/len(ids),wait_accuracy=correct[3]/len(ids),joint_accuracy=joint/len(ids),sum_head_nll=total_loss/len(ids),per_work=perwork,repeat_last_pitch_accuracy=repeat_base/len(ids))

def rollout(m,context,durations,waits,last_only=False):
 context=list(context);out=[];m.eval()
 with torch.no_grad():
  for _ in range(96):
   features=observed_features(context,last_only);x=torch.tensor([features]);z=m(x,torch.tensor([len(features)]));p,r,d,w=[int(a.argmax()) for a in z]
   # Stop unknown timing predictions rather than quietly substituting a value.
   if d==0 or w==0:return dict(events=out,stopped='unknown_timing_class',same24=any(len({e['pitch'] for e in out[i:i+24]})==1 for i in range(max(0,len(out)-23))))
   token=dict(role='grace' if r else 'note',pitch=p,written_duration_quarters=durations[d]);out.append(dict(**token,wait_quarters=waits[w]))
   if waits[w]!='0':context.append(dict(role='rest',pitch=None,written_duration_quarters=waits[w]))
   context.append(token);context=context[-64:]
 return dict(events=out,stopped=None,same24=any(len({e['pitch'] for e in out[i:i+24]})==1 for i in range(73)))

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);run=ROOT/'training/runs/written-attacks-v91';run.mkdir(exist_ok=False)
 archive=ROOT/'training/research-archives/spacing-events-v90/review-records.jsonl.gz';raw=gzip.decompress(archive.read_bytes());meta=json.loads((ROOT/'training/reports/spacing-events-v90-audit.json').read_text());assert hashlib.sha256(raw).hexdigest()==meta['uncompressed_sha256'];rows=[json.loads(s) for s in raw.splitlines()];train=[i for i,r in enumerate(rows) if r['canonical_work'] not in VAL];val=[i for i,r in enumerate(rows) if r['canonical_work'] in VAL];assert {rows[i]['canonical_work'] for i in train}.isdisjoint({rows[i]['canonical_work'] for i in val})
 durations=['UNKNOWN']+sorted({rows[i]['target']['written_duration_quarters'] for i in train},key=Fraction);waits=['UNKNOWN']+sorted({wait(rows[i]) for i in train},key=Fraction);dv={v:i for i,v in enumerate(durations)};wv={v:i for i,v in enumerate(waits)}
 # Roster fixed from validation source positions, never selected by model scores.
 roster=[]
 for line in sorted({rows[i]['source_line'] for i in val}):
  candidates=[i for i in val if rows[i]['source_line']==line]
  for index in [0,7,15,31,63,127,255]:
   if index<len(candidates):roster.append(candidates[index])
 protocol=dict(data_sha256=meta['uncompressed_sha256'],train_work_groups=sorted({rows[i]['canonical_work'] for i in train}),validation_work_groups=VAL,train_records=len(train),validation_records=len(val),seeds=SEEDS,epochs=EPOCHS,batch=BATCH,learning_rate=.001,variants=['full_history','last_attack_only'],initialization='from scratch, same state per seed',loss='pitch + .3 role + .3 written duration + .3 waiting duration',checkpoint_selection='final epoch only, every seed reported',durations=durations,waits=waits,validation_unknown_duration=sum(rows[i]['target']['written_duration_quarters'] not in dv for i in val),validation_unknown_wait=sum(wait(rows[i]) not in wv for i in val),roster=[{k:rows[i][k] for k in ['canonical_work','source_line','source_target_event_index']} for i in roster],limitations=['Six small source work groups; validation has been inspected during curation and is not a sealed test.','Equal weight per target, not per work; per-work counts/accuracy reported.','Waiting-time head predicts summed intervening written timing, not rest/skip subtype or expressive performance.','Autoregressive wait is represented as a generic rest; a pilot rollout is not a faithful notation-to-performance renderer.','Final weights are personal research candidates, not commercially cleared/installed/promoted models.'])
 (ROOT/'training/reports/written-attacks-v91-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');results=[];start=time.time();weights=ROOT/'training/weights/research';weights.mkdir(exist_ok=True)
 for seed in SEEDS:
  torch.manual_seed(seed);initial=WrittenAttackModel(len(durations),len(waits)).state_dict()
  for variant in protocol['variants']:
   m=WrittenAttackModel(len(durations),len(waits));m.load_state_dict(initial);opt=torch.optim.AdamW(m.parameters(),lr=.001);rng=random.Random(seed);views=[observed_features(r['observed'],variant=='last_attack_only') for r in rows];logs=[];steps=0
   for epoch in range(EPOCHS):
    order=list(train);rng.shuffle(order);m.train();summed=0
    for at in range(0,len(order),BATCH):
     ids=order[at:at+BATCH];x,n,y=batch(rows,ids,views,dv,wv);z=m(x,n);loss=sum((1 if j==0 else .3)*F.cross_entropy(a,y[:,j]) for j,a in enumerate(z));opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();steps+=1;summed+=float(loss.detach())*len(ids)
    logs.append(dict(epoch=epoch+1,train_loss=summed/len(train)));print(seed,variant,epoch+1,logs[-1]['train_loss'],flush=True)
   final=evaluate(m,rows,val,views,dv,wv);train_metrics=evaluate(m,rows,train,views,dv,wv)
   # Free generation uses the same context-view ablation as training.
   cases=[dict(roster_index=k,**rollout(m,rows[i]['observed'],durations,waits,variant=='last_attack_only')) for k,i in enumerate(roster)]
   file=weights/f'written-attacks-v91-{variant}-seed{seed}.safetensors';save_file(m.state_dict(),str(file));torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=rng.getstate(),torch_rng=torch.get_rng_state(),protocol=protocol),run/f'{variant}-seed{seed}-resume.pt')
   results.append(dict(seed=seed,variant=variant,parameters=sum(p.numel() for p in m.parameters()),updates=steps,epochs=logs,train=train_metrics,validation=final,weight_path=str(file.relative_to(ROOT)),weight_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),rollout_same24=sum(c['same24'] for c in cases),rollout_unknown_stops=sum(c['stopped'] is not None for c in cases),rollouts=cases));print('FINAL',seed,variant,json.dumps(final),flush=True)
 report=dict(status='SMALL_FROM_SCRATCH_HISTORY_ABLATION_NOT_MUSIC_APPROVAL',protocol=protocol,results=results,seconds=time.time()-start,optimizer_updates=sum(r['updates'] for r in results),music_quality_verified=False,installed=False)
 (ROOT/'training/reports/written-attacks-v91-training.json').write_text(json.dumps(report,indent=2)+'\n')
 print('COMPLETE',[(r['seed'],r['variant'],r['validation']['pitch_accuracy'],r['rollout_same24']) for r in results],flush=True)
if __name__=='__main__':main()
