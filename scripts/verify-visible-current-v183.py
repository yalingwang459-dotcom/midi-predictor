#!/usr/bin/env python3
"""Replay current-info training and raw160step feedback with identical parents."""
import gzip,hashlib,importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.visible_current_note import VisibleCurrentModel,expand_visible_parent
from training.attack_onset_delta import onset_attack_loss
from training.fixed_size_batches import full_batches

def mod(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
 torch.set_num_threads(1);h=mod('verify183','scripts/train-visible-current-v183.py');equal=mod('equal183','scripts/verify-timeline-comparison-v173.py').equal;old,parent,rows,vocab,deltas,events,trace,full,b,seq,metadata=h.data();report=json.loads((ROOT/'training/reports/visible-current-v183.json').read_text());assert report['complete'];assert parent.sha(ROOT/'training/reports/visible-current-v183-protocol.json')==report['protocol_sha256'];folder=ROOT/'training/research-archives/visible-current-v183';verified=[]
 for seed in (17,29):
  original=torch.load(ROOT/f'training/research-archives/persistent-memory-v180/persistent-{seed}-1280.pt',weights_only=False);initial=[]
  for arm in ('control','visible_current'):
   name=f'{arm}-{seed}';run=next(r for r in report['results'] if r['arm']==arm and r['seed']==seed);model=VisibleCurrentModel(len(vocab['durations']),len(vocab['waits']),len(deltas),arm=='visible_current');expanded=expand_visible_parent(original,model);initial.append(expanded);model.load_state_dict(expanded['model']);assert h.metrics(model,seq,metadata,b,rows,full,vocab)=={k:v for k,v in run['curve'][0].items() if k!='step'}
   saved=torch.load(folder/(name+'-1408.pt'),weights_only=False);final=torch.load(folder/(name+'-1536.pt'),weights_only=False);model.load_state_dict(saved['model']);opt=torch.optim.AdamW(model.parameters(),lr=.001);opt.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['rng']);schedule=list(full_batches(list(range(851)),seed,1536,64))
   for step,ids in schedule[1408:]:
    model.train();opt.zero_grad();loss=onset_attack_loss(model.queries(seq,ids,metadata),old.subset(b,ids));loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
   equal(model.state_dict(),final['model']);equal(opt.state_dict(),final['optimizer']);assert parent.sha(folder/(name+'-1536.pt'))==run['final_checkpoint_sha256'];assert h.metrics(model,seq,metadata,b,rows,full,vocab)=={k:v for k,v in run['curve'][-1].items() if k!='step'};model.eval();raw,summary=h.feedback(model,rows,vocab,deltas,events,trace);payload=(folder/(name+'-feedback.json.gz')).read_bytes();assert hashlib.sha256(payload).hexdigest()==run['feedback_sha256'];assert json.loads(gzip.decompress(payload))==raw;assert summary==run['feedback'];verified.append(dict(seed=seed,arm=arm,bit_exact_optimizer_updates=128,raw160step_cases=10))
  equal(initial[0],initial[1])
 parent.write(ROOT/'training/reports/visible-current-v183-verification.json',dict(verified=verified,matched_expanded_model_optimizer_rng=True,bit_exact_optimizer_updates=512,raw160step_cases_replayed=40,verification_updates_not_new_training_budget=True,promoted=False,installed=False));print('Verified512optimizer steps/40raw160step cases')
if __name__=='__main__':main()
