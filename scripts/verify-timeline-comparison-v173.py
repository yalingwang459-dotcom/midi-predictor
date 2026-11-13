#!/usr/bin/env python3
"""Replay each saved middle optimizer state and every final raw feedback probe."""
import gzip,hashlib,importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.attack_timeline import TimelineAttackModel
from training.attack_onset_delta import onset_attack_loss
from training.fixed_size_batches import full_batches

def equal(a,b):
 if torch.is_tensor(a):assert torch.equal(a,b)
 elif isinstance(a,dict):
  assert a.keys()==b.keys()
  for k in a:equal(a[k],b[k])
 elif isinstance(a,(list,tuple)):
  assert len(a)==len(b)
  for x,y in zip(a,b):equal(x,y)
 else:assert a==b

def main():
 spec=importlib.util.spec_from_file_location('train173',ROOT/'scripts/train-timeline-comparison-v173.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);torch.set_num_threads(1);report=json.loads((ROOT/'training/reports/timeline-comparison-v173.json').read_text());assert report['complete'];protocol=ROOT/'training/reports/timeline-comparison-v173-protocol.json';assert report['protocol_sha256']==h.sha(protocol);rows,vocab,deltas,events,trace,timeline,old,batches=h.data();folder=ROOT/'training/research-archives/timeline-comparison-v173';verified=[]
 for seed in (17,29):
  torch.manual_seed(seed);initial=TimelineAttackModel(len(vocab['durations']),len(vocab['waits']),len(deltas)).state_dict();initial_models=[]
  for arm in ('written','timeline'):
   # Independently check both arms' declared step0 metric from same tensors.
   m=TimelineAttackModel(len(vocab['durations']),len(vocab['waits']),len(deltas));m.load_state_dict(initial);initial_models.append({k:v.clone() for k,v in m.state_dict().items()});result=next(r for r in report['results'] if r['seed']==seed and r['arm']==arm);assert h.fit_metrics(m,batches[arm])=={k:v for k,v in result['curve'][0].items() if k!='step'}
   middle=torch.load(folder/f'{arm}-{seed}-128.pt',weights_only=False);final=torch.load(folder/f'{arm}-{seed}-256.pt',weights_only=False);saved=final if '--feedback-only' in sys.argv else middle;m.load_state_dict(saved['model']);opt=torch.optim.AdamW(m.parameters(),lr=.001);opt.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['rng']);schedule=list(full_batches(list(range(851)),seed,256,64));assert hashlib.sha256(json.dumps(schedule).encode()).hexdigest()==result['schedule_sha256']
   for step,ids in ([] if '--feedback-only' in sys.argv else schedule[128:]):
    m.train();opt.zero_grad();b=h.subset(batches[arm],ids);loss=onset_attack_loss(m(b),b);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
   equal(m.state_dict(),final['model']);equal(opt.state_dict(),final['optimizer']);assert h.fit_metrics(m,batches[arm])=={k:v for k,v in result['curve'][-1].items() if k!='step'}
   raw,summary=h.feedback(m,arm,rows,vocab,deltas,events,trace,timeline,old);stored=(folder/f'{arm}-{seed}-feedback.json.gz').read_bytes();assert hashlib.sha256(stored).hexdigest()==result['feedback_sha256'];assert json.loads(gzip.decompress(stored))==raw;assert summary==result['feedback'];assert h.sha(folder/f'{arm}-{seed}-256.pt')==result['final_checkpoint_sha256'];verified.append(dict(arm=arm,seed=seed,optimizer_updates_replayed=128,raw_feedback_cases_replayed=10))
  equal(initial_models[0],initial_models[1])
 output=dict(verified=verified,bit_exact_optimizer_updates=512,raw_feedback_cases=40,matched_initial_states_verified=True,new_experiment_updates=1024,verification_updates_not_new_training_budget=True,source_positions=851,independent_heldout_works=0,promoted=False)
 if '--feedback-only' in sys.argv:
  output['bit_exact_optimizer_updates']=0
  for v in output['verified']:v['optimizer_updates_replayed']=0
 h.write(ROOT/('training/reports/timeline-comparison-v173-feedback-verification.json' if '--feedback-only' in sys.argv else 'training/reports/timeline-comparison-v173-verification.json'),output);print(json.dumps(output,indent=2))
if __name__=='__main__':main()
