#!/usr/bin/env python3
"""Exact final-half optimizer and 160step cache-feedback replay."""
import gzip,hashlib,importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.persistent_attack_memory import PersistentAttackModel
from training.long_attack_window import WindowAttackModel
from training.attack_onset_delta import onset_attack_loss
from training.fixed_size_batches import full_batches

def mod(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
 torch.set_num_threads(1);h=mod('verify180','scripts/train-persistent-memory-v180.py');equal=mod('equal180','scripts/verify-timeline-comparison-v173.py').equal;old,parent,rows,vocab,deltas,events,trace,full,b,seq=h.data();rp=ROOT/'training/reports/persistent-memory-v180.json';report=json.loads(rp.read_text());assert report['complete'];assert parent.sha(ROOT/'training/reports/persistent-memory-v180-protocol.json')==report['protocol_sha256'];folder=ROOT/'training/research-archives/persistent-memory-v180';verified=[]
 for seed in (17,29):
  original=torch.load(ROOT/f'training/research-archives/long-window-v178/window128-{seed}-1024.pt',weights_only=False);initial=[]
  for arm in ('window128','persistent'):
   name=f'{arm}-{seed}';run=next(r for r in report['results'] if r['arm']==arm and r['seed']==seed);model=PersistentAttackModel(len(vocab['durations']),len(vocab['waits']),len(deltas)) if arm=='persistent' else WindowAttackModel(len(vocab['durations']),len(vocab['waits']),len(deltas),128);model.load_state_dict(original['model']);initial.append({k:v.clone() for k,v in model.state_dict().items()});assert h.metrics(model,arm,seq,b,rows,full,vocab)=={k:v for k,v in run['curve'][0].items() if k!='step'}
   saved=torch.load(folder/(name+'-1152.pt'),weights_only=False);final=torch.load(folder/(name+'-1280.pt'),weights_only=False);model.load_state_dict(saved['model']);opt=torch.optim.AdamW(model.parameters(),lr=.001);opt.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['rng']);schedule=list(full_batches(list(range(851)),seed,1280,64))
   for step,ids in schedule[1152:]:
    model.train();opt.zero_grad();loss=onset_attack_loss(h.forward(model,arm,seq,b,ids),h.subset(b,ids));loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
   equal(model.state_dict(),final['model']);equal(opt.state_dict(),final['optimizer']);assert parent.sha(folder/(name+'-1280.pt'))==run['final_checkpoint_sha256'];assert h.metrics(model,arm,seq,b,rows,full,vocab)=={k:v for k,v in run['curve'][-1].items() if k!='step'};model.eval();raw,summary=h.feedback(model,arm,old,rows,vocab,deltas,events,trace);payload=(folder/(name+'-feedback.json.gz')).read_bytes();assert hashlib.sha256(payload).hexdigest()==run['feedback_sha256'];assert json.loads(gzip.decompress(payload))==raw;assert summary==run['feedback'];verified.append(dict(seed=seed,arm=arm,bit_exact_optimizer_updates=128,raw160step_cases=10))
  equal(initial[0],initial[1])
 parent.write(ROOT/'training/reports/persistent-memory-v180-verification.json',dict(verified=verified,matched_initial_model_states=True,bit_exact_optimizer_updates=512,raw160step_cases_replayed=40,verification_updates_not_new_training_budget=True,promoted=False,installed=False));print('Verified512optimizer steps/40raw160step cases')
if __name__=='__main__':main()
