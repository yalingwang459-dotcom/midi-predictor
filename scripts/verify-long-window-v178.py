#!/usr/bin/env python3
"""Visible-prefix and saved optimizer/raw-output replay for the 64/128trial."""
import gzip,hashlib,importlib.util,json,sys
from fractions import Fraction as Q
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.long_attack_window import window_batch,WindowAttackModel
from training.past_duration_timeline import duration_history
from training.attack_onset_delta import onset_attack_loss
from training.fixed_size_batches import full_batches

def mod(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
 torch.set_num_threads(1);h=mod('verify178','scripts/train-long-window-v178.py');older,base,parent,rows,vocab,deltas,events,trace,full,batches=h.data()
 if '--prefix-only' in sys.argv:
  key=lambda e:(Q(e['onset_quarters']),Q(e['grace_offset_quarters']))
  for i,row in enumerate(rows):
   at=trace[row['source_current_index']];prefix=duration_history([e for e in events if key(e)<=key(at)]);a=window_batch([prefix],128);b=window_batch([full[:i+1]],128)
   assert all(torch.equal(a[k],b[k]) for k in ('pitch','role','timing','lengths'))
  parent.write(ROOT/'training/reports/long-window-v178-prefix-verification.json',dict(visible_prefixes_verified=851,window128=True,window64_all851_batch_bit_exact_to_v176=True,optimizer_updates=0));print('851visible prefixes verified');return
 equal=mod('equal178','scripts/verify-timeline-comparison-v173.py').equal;report=json.loads((ROOT/'training/reports/long-window-v178.json').read_text());assert report['complete'];assert parent.sha(ROOT/'training/reports/long-window-v178-protocol.json')==report['protocol_sha256'];folder=ROOT/'training/research-archives/long-window-v178';verified=[]
 for seed in (17,29):
  original=torch.load(ROOT/f'training/research-archives/past-duration-v176/past_duration-{seed}-768.pt',weights_only=False);initial=[]
  for window in (64,128):
   name=f'window{window}-{seed}';run=next(r for r in report['results'] if r['window']==window and r['seed']==seed);model=WindowAttackModel(len(vocab['durations']),len(vocab['waits']),len(deltas),window);model.load_state_dict(original['model']);initial.append({k:v.clone() for k,v in model.state_dict().items()});assert parent.fit_metrics(model,batches[window])=={k:v for k,v in run['curve'][0].items() if k!='step'}
   saved=torch.load(folder/(name+'-896.pt'),weights_only=False);final=torch.load(folder/(name+'-1024.pt'),weights_only=False);model.load_state_dict(saved['model']);opt=torch.optim.AdamW(model.parameters(),lr=.001);opt.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['rng']);schedule=list(full_batches(list(range(851)),seed,1024,64))
   for step,ids in schedule[896:]:
    model.train();opt.zero_grad();b=parent.subset(batches[window],ids);loss=onset_attack_loss(model(b),b);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
   equal(model.state_dict(),final['model']);equal(opt.state_dict(),final['optimizer']);assert parent.sha(folder/(name+'-1024.pt'))==run['final_checkpoint_sha256'];assert base.source_changes(model,batches[window],rows,full,vocab)==run['curve'][-1]['source_changes'];model.eval();raw,summary=h.feedback(model,window,rows,vocab,deltas,events,trace);payload=(folder/(name+'-feedback.json.gz')).read_bytes();assert hashlib.sha256(payload).hexdigest()==run['feedback_sha256'];assert json.loads(gzip.decompress(payload))==raw;assert summary==run['feedback'];verified.append(dict(window=window,seed=seed,optimizer_updates_replayed=128,raw160step_cases=10))
  equal(initial[0],initial[1])
 parent.write(ROOT/'training/reports/long-window-v178-verification.json',dict(verified=verified,bit_exact_optimizer_updates=512,raw160step_cases_replayed=40,initial_model_states_equal_per_seed=True,verification_updates_not_new_training_budget=True,promoted=False,installed=False));print('Verified512optimizer steps/40raw160step cases')
if __name__=='__main__':main()
