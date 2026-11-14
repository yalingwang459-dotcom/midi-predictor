#!/usr/bin/env python3
"""Bit-exact final-half continuation replay and full raw feedback verification."""
import gzip,hashlib,importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.attack_timeline import TimelineAttackModel
from training.attack_onset_delta import onset_attack_loss
from training.fixed_size_batches import full_batches

def mod(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
 torch.set_num_threads(1);budget=mod('budget175verify','scripts/train-timeline-budget-v175.py');h=budget.helper();equal=mod('equal175','scripts/verify-timeline-comparison-v173.py').equal;report=json.loads((ROOT/'training/reports/timeline-budget-v175.json').read_text());assert report['complete'];assert h.sha(ROOT/'training/reports/timeline-budget-v175-protocol.json')==report['protocol_sha256'];rows,vocab,deltas,events,trace,timeline,old,batches=h.data();folder=ROOT/'training/research-archives/timeline-budget-v175';verified=[]
 for run in report['results']:
  arm,seed=run['arm'],run['seed'];name=f'{arm}-{seed}';middle=torch.load(folder/(name+'-384.pt'),weights_only=False);final=torch.load(folder/(name+'-512.pt'),weights_only=False);model=TimelineAttackModel(len(vocab['durations']),len(vocab['waits']),len(deltas));model.load_state_dict(middle['model']);opt=torch.optim.AdamW(model.parameters(),lr=.001);opt.load_state_dict(middle['optimizer']);torch.set_rng_state(middle['rng']);schedule=list(full_batches(list(range(851)),seed,512,64))
  for step,ids in schedule[384:]:
   model.train();opt.zero_grad();b=h.subset(batches[arm],ids);loss=onset_attack_loss(model(b),b);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
  equal(model.state_dict(),final['model']);equal(opt.state_dict(),final['optimizer']);assert h.sha(folder/(name+'-512.pt'))==run['final_checkpoint_sha256'];assert h.sha(ROOT/f'training/research-archives/timeline-comparison-v173/{name}-256.pt')==run['parent_checkpoint_sha256'];assert h.fit_metrics(model,batches[arm])=={k:v for k,v in run['curve'][-1].items() if k not in ('step','source_changes')};assert budget.source_changes(model,batches[arm],rows,timeline,vocab)==run['curve'][-1]['source_changes']
  raw,summary=h.feedback(model,arm,rows,vocab,deltas,events,trace,timeline,old);payload=(folder/(name+'-feedback.json.gz')).read_bytes();assert hashlib.sha256(payload).hexdigest()==run['feedback_sha256'];assert json.loads(gzip.decompress(payload))==raw;assert summary==run['feedback'];verified.append(dict(arm=arm,seed=seed,bit_exact_updates=128,raw_feedback_cases=10))
 result=dict(verified=verified,bit_exact_optimizer_updates=512,source_fit_and_conditional_checks=4,raw_feedback_cases_replayed=40,verification_updates_not_additional_experiment_training=True,promoted=False,installed=False);h.write(ROOT/'training/reports/timeline-budget-v175-verification.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
