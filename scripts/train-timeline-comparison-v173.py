#!/usr/bin/env python3
"""Isolated one-work fit/feedback experiment; never a generalization benchmark."""
import copy,gzip,hashlib,json,sys
from collections import Counter
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.attack_timeline import source_timeline,timeline_batch,TimelineAttackModel,timeline_rollout
from training.attack_candidate_batch import candidate_batch
from training.attack_onset_delta import add_onset_labels,onset_attack_loss
from training.typed_attack_clock import observed_clock_batch
from training.typed_attack_rollout import rollout as written_rollout
from training.staff_notation_observer import read_staff_export
from training.causal_tie_attacks import causal_tie_attacks
from training.fixed_size_batches import full_batches

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,obj):p.write_text(json.dumps(obj,indent=2)+'\n')
def control_input(b):
 return dict(schema='attack_timeline_v1',pitch=b['pitch'],role=b['role'],lengths=b['lengths'],timing=torch.cat((b['log_written_duration'][:,:,None],torch.zeros_like(b['log_written_duration'])[:,:,None],b['observed_clock']),-1))
def data():
 path=ROOT/'training/research-archives/attack-examples-v166/candidates.json.gz';vocab=json.loads((ROOT/'training/reports/attack-integration-v167.json').read_text());assert sha(path)==vocab['source_candidate_sha256'];rows=json.loads(gzip.decompress(path.read_bytes()))['rows'];deltas=json.loads((ROOT/'training/reports/onset-delta-v170.json').read_text())['onset_vocabulary'];events=read_staff_export(ROOT/'training/research-archives/principal-execution-v162/op50/principal.tsv')[0][0];trace=causal_tie_attacks(events)['trace'];timeline=source_timeline(events);old=candidate_batch(rows,vocab['durations'],vocab['waits']);old['observed_clock']=observed_clock_batch(rows,trace);labels=add_onset_labels(old,rows,deltas);batches={'written':control_input(old),'timeline':timeline_batch([timeline[:i+1] for i in range(len(rows))])}
 for b in batches.values():
  for k in ('labels','label_mask','onset_labels','onset_mask'):b[k]=labels[k]
 return rows,vocab,deltas,events,trace,timeline,old,batches

def subset(b,ids):
 out={k:v[ids] if torch.is_tensor(v) else v for k,v in b.items()};width=int(out['lengths'].max())
 for k in ('pitch','role','timing'):out[k]=out[k][:,:width]
 return out

def fit_metrics(model,b):
 model.eval()
 with torch.no_grad():
  z=model(b);loss=float(onset_attack_loss(z,b));pred=torch.stack([h.argmax(-1) for h in z[:4]],-1);accuracies=[]
  for k in range(4):
   mask=b['label_mask'][:,k];accuracies.append(float((pred[mask,k]==b['labels'][mask,k]).float().mean()))
  mask=b['onset_mask'];onset=float((z[4].argmax(-1)[mask]==b['onset_labels'][mask]).float().mean())
 return dict(source_fit_loss=loss,source_fit_head_accuracy=accuracies,source_fit_onset_accuracy=onset,scope='same TRAIN work/positions, no heldout estimate')
class ControlWrapper(torch.nn.Module):
 def __init__(self,m):super().__init__();self.m=m
 def forward(self,b):return self.m(control_input(b))

def feedback(model,arm,rows,vocab,deltas,events,trace,timeline,old):
 ties={(e['onset_quarters'],e['grace_offset_quarters']) for e in events if e['kind']=='tie'};records=[]
 for i in (0,1,8,32,64,128,256,400,600,800):
  if arm=='timeline':r=timeline_rollout(model,timeline[:i+1],vocab['durations'],vocab['waits'],deltas)
  else:
   e=trace[rows[i]['source_current_index']];state=dict(pitch=e['pitch_midi'],is_grace=e['is_grace'],pending_tie=(e['onset_quarters'],e['grace_offset_quarters']) in ties,onset_quarters=e['onset_quarters'],written_duration_quarters=e['duration_quarters'],bar_position_quarters=e['bar_position_quarters']);clock=old['observed_clock'][i,:len(rows[i]['observed'])].tolist();r=written_rollout(ControlWrapper(model),rows[i]['observed'],clock,state,e['meter'],vocab['durations'],vocab['waits'],deltas)
  records.append(dict(candidate_index=i,**r))
 summary=Counter();stops=Counter(r['stop'] for r in records)
 for r in records:
  notes=r['events'];p=[n['pitch'] for n in notes];ds=r.get('decisions',r.get('diagnostics',[]))[1:];summary['generated_attacks']+=len(p)
  summary['same24_cases']+=int(any(len(set(p[j:j+24]))==1 for j in range(len(p)-23)))
  summary['two_pitch_cycle8_cases']+=int(any(len(set(p[j:j+8]))==2 and all(p[k]==p[k-2] for k in range(j+2,j+8)) for j in range(len(p)-7)))
  summary['directional24_cases']+=int(any(all(p[k]>p[k-1] for k in range(j+1,j+24)) or all(p[k]<p[k-1] for k in range(j+1,j+24)) for j in range(len(p)-23)))
  summary['varied_duration_cases']+=int(len({n['notated_duration_quarters'] for n in notes})>1)
  summary['overlaps']+=sum(d.get('overlap',False) for d in ds);summary['silence_head_disagreements']+=sum(d.get('silence_head_disagrees',False) for d in ds)
 return records,dict(stops=dict(stops),**summary)

def main():
 report_path=ROOT/'training/reports/timeline-comparison-v173.json';folder=ROOT/'training/research-archives/timeline-comparison-v173';protocol_path=ROOT/'training/reports/timeline-comparison-v173-protocol.json'
 if report_path.exists() and json.loads(report_path.read_text()).get('complete'):
  assert sha(protocol_path)==json.loads(report_path.read_text())['protocol_sha256'];print('Completed experiment:0new updates');return
 torch.set_num_threads(1);rows,vocab,deltas,events,trace,timeline,old,batches=data();folder.mkdir(exist_ok=True)
 protocol=dict(seeds=[17,29],arms=['written','timeline'],updates_per_run=256,batch_size=64,optimizer='AdamW lr0.001 default betas/weight_decay; gradnorm clip1',source_candidate_sha256=sha(ROOT/'training/research-archives/attack-examples-v166/candidates.json.gz'),work_group='BeethovenLv:Romances:Op40-Op50:all-arrangements',scope='Isolated fresh-model Op50TRAIN-only sandbox,851positions. No validation/test partition inside this work, no global source/split admission or historical-clearance claim. No other weights/checkpoints loaded. Both works remain excluded from heldout claims for this sandbox.',license_evidence='Pinned original source headers Public Domain, attribution retained in v161',comparison='Matched31input48hiddenGRU parameters/initialization/source IDs/targets/optimizer/budget. Representation package differs:64writtenevents duration/rest/continuations vs64attacks interonset+validity. No claim single-feature ablation.',metric_scope='Source-fit and10reused-source-context raw96feedback probes; not generalization, cross-style or listening evidence',promotion_allowed=False,installed=False)
 if protocol_path.exists():assert json.loads(protocol_path.read_text())==protocol
 else:write(protocol_path,protocol)
 results=[]
 for seed in protocol['seeds']:
  torch.manual_seed(seed);initial=TimelineAttackModel(len(vocab['durations']),len(vocab['waits']),len(deltas)).state_dict();schedule=list(full_batches(list(range(len(rows))),seed,256,64));schedule_sha=hashlib.sha256(json.dumps(schedule).encode()).hexdigest()
  for arm in protocol['arms']:
   name=f'{arm}-{seed}';result_file=folder/(name+'.json')
   if result_file.exists():results.append(json.loads(result_file.read_text()));continue
   model=TimelineAttackModel(len(vocab['durations']),len(vocab['waits']),len(deltas));model.load_state_dict(initial);optimizer=torch.optim.AdamW(model.parameters(),lr=.001);curve=[];start=0
   resume=folder/(name+'-128.pt')
   if resume.exists():
    saved=torch.load(resume,weights_only=False);model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['rng']);curve=saved['curve'];start=128
   else:curve.append(dict(step=0,**fit_metrics(model,batches[arm])))
   for step,ids in schedule[start:]:
    model.train();optimizer.zero_grad();b=subset(batches[arm],ids);loss=onset_attack_loss(model(b),b);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
    if step+1 in (128,256):
     curve.append(dict(step=step+1,**fit_metrics(model,batches[arm])));torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),rng=torch.get_rng_state(),curve=curve,step=step+1,schedule_sha256=schedule_sha),folder/(name+f'-{step+1}.pt'));print(name,step+1,curve[-1]['source_fit_loss'],flush=True)
   raw,summary=feedback(model,arm,rows,vocab,deltas,events,trace,timeline,old);blob=gzip.compress(json.dumps(raw,separators=(',',':')).encode(),mtime=0);(folder/(name+'-feedback.json.gz')).write_bytes(blob);result=dict(arm=arm,seed=seed,updates=256,schedule_sha256=schedule_sha,curve=curve,feedback=summary,feedback_sha256=hashlib.sha256(blob).hexdigest(),final_checkpoint_sha256=sha(folder/(name+'-256.pt')));write(result_file,result);results.append(result)
 write(report_path,dict(complete=True,protocol_sha256=sha(protocol_path),new_optimizer_updates=1024,results=results,promoted=False,installed=False,limits=protocol['metric_scope']));print('Complete:1024optimizer updates, no promotion',flush=True)
if __name__=='__main__':main()
