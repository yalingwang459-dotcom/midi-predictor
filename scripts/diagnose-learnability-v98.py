#!/usr/bin/env python3
"""Memorization sanity check on32real training mappings, never a music candidate."""
import gzip,hashlib,importlib.util,json,sys,time,math
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from training.meter_written_attack import MeterWrittenModel
from training.relative_written_attack import masked_heads
from training.learnability_subset import choose_subset,feature_key
ROOT=Path(__file__).resolve().parents[1]
def load_pilot():
 spec=importlib.util.spec_from_file_location('expanded',ROOT/'scripts/train-expanded-corpus-v97.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def gradients(model):
 result={}
 for prefix in ['pitch','role','rnn','heads']:
  values=[p.grad.detach().square().sum() for name,p in model.named_parameters() if name.startswith(prefix) and p.grad is not None];result[prefix]=float(torch.stack(values).sum().sqrt()) if values else 0.
 return result

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);pilot=load_pilot();base=pilot.load_base();p=json.loads((ROOT/'training/reports/expanded-corpus-v97-protocol.json').read_text());raw=gzip.decompress((ROOT/'training/research-archives/spacing-events-v90/review-records.jsonl.gz').read_bytes());newraw=gzip.decompress((ROOT/'training/research-archives/division-sources-v96/review-records.jsonl.gz').read_bytes());assert hashlib.sha256(raw).hexdigest()==p['data_sha256'] and hashlib.sha256(newraw).hexdigest()==p['new_record_sha256'];old=[json.loads(s) for s in raw.splitlines()];new=[json.loads(s) for s in newraw.splitlines()];rows=old+new;training=[i for i,r in enumerate(rows) if i>=len(old) or r['canonical_work'] in p['train_work_groups']];validation=[i for i,r in enumerate(old) if r['canonical_work'] in p['validation_work_groups']];views,timings,states,hashes=pilot.prepare(rows,base);assert hashes==p['source_hashes'];chosen=choose_subset(rows,views,training,32,8);assert set(chosen).isdisjoint(validation)
 dv={v:i for i,v in enumerate(p['durations'])};wv={v:i for i,v in enumerate(p['waits'])};x,n,y,anchors=base.batch(rows,chosen,views,dv,wv)
 # Exact-input empirical ceilings describe ambiguity, not generalization ability.
 groups=defaultdict(Counter)
 for i in training:groups[feature_key(views[i])][rows[i]['target']['pitch']-rows[i]['observed'][-1]['pitch']]+=1
 ceiling=sum(max(c.values()) for c in groups.values())/len(training)
 protocol=dict(source_protocol_sha256=hashlib.sha256((ROOT/'training/reports/expanded-corpus-v97-protocol.json').read_bytes()).hexdigest(),data_sha256=p['data_sha256'],new_record_sha256=p['new_record_sha256'],source_hashes=hashes,seeds=p['seeds'],selected_count=32,min_context=8,selection='Round-robin training works, SHA256source identity order, unique float32neural input. No target/prediction/music-quality selection.',selected=[{**{k:rows[i][k] for k in ['canonical_work','split_group','source_line','source_target_event_index']},'neural_input_sha256':feature_key(views[i])} for i in chosen],training_work_counts=dict(Counter(rows[i]['canonical_work'] for i in chosen)),training_only=True,held_out_records_used_for_selection=0,objective='Unchanged pitch + .3 role + .3 written duration + .3 wait',optimizer='AdamW lr.001 weight_decay.01 gradient_clip1',full_batch=32,checkpoints=[0,204,1024],maximum_updates=1024,stopping='Fixed final budget, no early stopping or best-seed choice',train_pitch_majority_baseline=float(Counter(y[:,0].tolist()).most_common(1)[0][1]/len(chosen)),full_training_exact_neural_input_pitch_lookup_ceiling=ceiling,full_training_unique_inputs=len(groups),scope='Diagnostic memorization only; not music training success, not a production candidate or copied-melody generator.')
 out=ROOT/'training/research-archives/learnability-v98';out.mkdir(exist_ok=True);subset_raw=''.join(json.dumps(rows[i],separators=(',',':'))+'\n' for i in chosen).encode()
 with (out/'selected-records.jsonl.gz').open('wb') as f:
  with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as z:z.write(subset_raw)
 protocol['selected_records_sha256']=hashlib.sha256(subset_raw).hexdigest();(ROOT/'training/reports/learnability-v98-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');run=ROOT/'training/runs/learnability-v98';run.mkdir(exist_ok=False);results=[];start=time.time()
 for seed in p['seeds']:
  torch.manual_seed(seed);m=MeterWrittenModel(len(p['durations']),len(p['waits']));initial={k:v.detach().clone() for k,v in m.state_dict().items()};opt=torch.optim.AdamW(m.parameters(),lr=.001);logs=[dict(updates=0,subset_metrics=base.evaluate(m,rows,chosen,views,dv,wv))];snapshots=[];gradlog=[]
  for step in range(1,1025):
   m.train();z=masked_heads(m,x,n,anchors,'relative');loss=sum((1 if j==0 else .3)*F.cross_entropy(head,y[:,j]) for j,head in enumerate(z));assert torch.isfinite(loss);opt.zero_grad();loss.backward()
   if step in [1,204,1024]:gradlog.append(dict(updates=step,pre_clip_gradient_norms=gradients(m)))
   torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
   if step in [204,1024]:
    metrics=base.evaluate(m,rows,chosen,views,dv,wv);delta=math.sqrt(sum(float((v-initial[k]).square().sum()) for k,v in m.state_dict().items()));logs.append(dict(updates=step,subset_metrics=metrics,parameter_l2_delta=delta));file=ROOT/f'training/weights/research/learnability-v98-seed{seed}-step{step}.safetensors';save_file(m.state_dict(),str(file));snapshots.append(dict(updates=step,weight_path=str(file.relative_to(ROOT)),weight_sha256=hashlib.sha256(file.read_bytes()).hexdigest()));print(seed,step,metrics,flush=True)
  # Held-out evaluation happens once after all fixed-budget updates; not selection.
  heldout=base.evaluate(m,rows,validation,views,dv,wv);checkpoint=dict(model=m.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),seed=seed,updates=1024,protocol=protocol);torch.save(checkpoint,run/f'seed{seed}-resume.pt');results.append(dict(seed=seed,parameters=sum(p.numel() for p in m.parameters()),updates=1024,learning_curve=logs,gradients=gradlog,snapshots=snapshots,final_held_out_metrics=heldout,decision='DIAGNOSTIC_MEMORIZATION_ONLY_NOT_MUSIC_CANDIDATE'));print('FINAL',seed,'heldout',heldout,flush=True)
 report=dict(status='SMALL_TRAINING_SUBSET_LEARNABILITY_DIAGNOSTIC_ONLY',protocol=protocol,results=results,seconds=time.time()-start,optimizer_updates=2048,research_training_performed=True,music_quality_verified=False,installed=False,limitations=['Unique-input selection makes a consistent finite mapping learnable; memorization is not compositional generalization.','Lookup ceiling is empirical on exact source features, not a claim that a finite model can or should attain it.','Full-batch32repetitions and1024updates intentionally differ from prior corpus-wide training; no causal generalization comparison to v97.','No rollout, listener result, installer, Studio update or source-phrase retrieval is promoted.'])
 (ROOT/'training/reports/learnability-v98-training.json').write_text(json.dumps(report,indent=2)+'\n');print('COMPLETE',[(r['seed'],r['learning_curve'][-1]['subset_metrics']['pitch_accuracy']) for r in results],flush=True)
if __name__=='__main__':main()
