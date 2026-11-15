#!/usr/bin/env python3
"""Bitexact final-half optimizer replay and raw Op50 rollout reproduction."""
import gzip,importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.visible_current_note import VisibleCurrentModel
def main():
 torch.set_num_threads(1);s=importlib.util.spec_from_file_location('trial187',ROOT/'scripts/train-four-work-v187.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);h,lines,vocab,deltas,events,trace=m.data();writer=m.helper();folder=ROOT/'training/research-archives/four-work-v187';checks=[]
 for seed in (17,29):
  initial=[]
  for arm in ('two_works','four_works'):
   name=f'{arm}-{seed}';saved=torch.load(folder/(name+'-1920.pt'),weights_only=False);final=torch.load(folder/(name+'-2048.pt'),weights_only=False);initial.append(saved['curve'][0])
   model=VisibleCurrentModel(len(vocab['durations']),len(vocab['waits']),len(deltas),True);model.load_state_dict(saved['model']);opt=torch.optim.AdamW(model.parameters(),lr=.001);opt.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['rng'])
   for request in m.schedule(seed,lines)[128:]:
    model.train();opt.zero_grad();loss=m.loss_for(model,arm,lines,request);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
   assert all(torch.equal(value,final['model'][key]) for key,value in model.state_dict().items())
   for idx,state in opt.state_dict()['state'].items():
    for key,value in state.items():assert torch.equal(value,final['optimizer']['state'][idx][key])
   assert torch.equal(torch.get_rng_state(),final['rng'])
   model.eval();raw,summary=h.feedback(model,lines[0]['rows'],vocab,deltas,events,trace)
   assert raw==json.loads(gzip.decompress((folder/(name+'-feedback.json.gz')).read_bytes()));assert summary==json.loads((folder/(name+'.json')).read_text())['op50_reused_feedback']
   result=dict(seed=seed,arm=arm,bitexact_optimizer_updates_replayed=128,raw_160_step_probes_replayed=len(raw));checks.append(result);print(result,flush=True)
  assert initial[0]==initial[1]
 writer.write(ROOT/'training/reports/four-work-v187-verification.json',dict(checks=checks,verification_updates=512,initial_metrics_equal_both_arms_each_seed=True,weights_changed=False,scope='Verification replays, not new trained candidates or musicity certification. Development is excluded by frozen source-group guards.'))
if __name__=='__main__':main()
