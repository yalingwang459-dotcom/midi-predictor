#!/usr/bin/env python3
"""Source prefix causality, expanded-state equality, exact replay and feedback checks."""
import gzip,hashlib,importlib.util,json,sys
from fractions import Fraction as Q
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.past_duration_timeline import duration_history,duration_batch,PastDurationTimelineModel,expanded_parent
from training.fixed_size_batches import full_batches
from training.attack_onset_delta import onset_attack_loss

def mod(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def prefix_audit():
 h=mod('prefix176','scripts/train-past-duration-v176.py');base,parent,rows,vocab,deltas,events,trace,timeline,batches=h.data();full=duration_history(events);checks=0;key=lambda e:(Q(e['onset_quarters']),Q(e['grace_offset_quarters']))
 for i,row in enumerate(rows):
  at=trace[row['source_current_index']];visible=duration_history([e for e in events if key(e)<=key(at)]);a=duration_batch([visible]);b=duration_batch([full[:i+1]])
  assert all(torch.equal(a[k],b[k]) for k in ('pitch','role','timing','lengths'));assert torch.count_nonzero(a['timing'][0,len(visible[-64:])-1,-2:])==0;checks+=1
 parent.write(ROOT/'training/reports/past-duration-v176-prefix-verification.json',dict(source_visible_prefix_checks=checks,current_duration_always_hidden=True,unseen_current_tie_total_cannot_affect_input=True,optimizer_updates=0));print('PREFIX CHECKS',checks,flush=True)

def main():
 torch.set_num_threads(1)
 if '--prefix-only' in sys.argv:prefix_audit();return
 h=mod('verify176','scripts/train-past-duration-v176.py');base,parent,rows,vocab,deltas,events,trace,timeline,batches=h.data();equal=mod('equal176','scripts/verify-timeline-comparison-v173.py').equal;folder=ROOT/'training/research-archives/past-duration-v176';report=json.loads((ROOT/'training/reports/past-duration-v176.json').read_text());assert report['complete'];assert parent.sha(ROOT/'training/reports/past-duration-v176-protocol.json')==report['protocol_sha256'];verified=[]
 for seed in (17,29):
  original=torch.load(ROOT/f'training/research-archives/timeline-budget-v175/timeline-{seed}-512.pt',weights_only=False);initial=[]
  for arm in ('control','past_duration'):
   name=f'{arm}-{seed}';run=next(r for r in report['results'] if r['arm']==arm and r['seed']==seed);model=PastDurationTimelineModel(len(vocab['durations']),len(vocab['waits']),len(deltas));expanded=expanded_parent(original,model);model.load_state_dict(expanded['model']);initial.append(expanded);assert parent.fit_metrics(model,batches[arm])=={k:v for k,v in run['curve'][0].items() if k not in ('step','source_changes')}
   middle=torch.load(folder/(name+'-640.pt'),weights_only=False);final=torch.load(folder/(name+'-768.pt'),weights_only=False);model.load_state_dict(middle['model']);opt=torch.optim.AdamW(model.parameters(),lr=.001);opt.load_state_dict(middle['optimizer']);torch.set_rng_state(middle['rng']);schedule=list(full_batches(list(range(851)),seed,768,64))
   for step,ids in schedule[640:]:
    model.train();opt.zero_grad();b=parent.subset(batches[arm],ids);loss=onset_attack_loss(model(b),b);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
   equal(model.state_dict(),final['model']);equal(opt.state_dict(),final['optimizer']);assert parent.sha(folder/(name+'-768.pt'))==run['final_checkpoint_sha256'];assert base.source_changes(model,batches[arm],rows,timeline,vocab)==run['curve'][-1]['source_changes'];model.eval();raw,summary=h.feedback(model,arm=='past_duration',rows,vocab,deltas,events,trace);payload=(folder/(name+'-feedback.json.gz')).read_bytes();assert hashlib.sha256(payload).hexdigest()==run['feedback_sha256'];assert json.loads(gzip.decompress(payload))==raw;assert summary==run['feedback'];verified.append(dict(seed=seed,arm=arm,bit_exact_optimizer_updates=128,raw_feedback_cases=10))
  equal(initial[0],initial[1])
 parent.write(ROOT/'training/reports/past-duration-v176-verification.json',dict(verified=verified,matched_expanded_initial_model_optimizer_rng=True,bit_exact_optimizer_updates=512,raw_feedback_cases=40,verification_updates_not_new_experiment_budget=True,promoted=False));print('Verified512optimizer replays/40rawfeedback cases',flush=True)
if __name__=='__main__':main()
