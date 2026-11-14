#!/usr/bin/env python3
"""Replay final optimizer halves and raw rollouts; never changes saved weights."""
import copy,gzip,importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.visible_current_note import VisibleCurrentModel
from training.attack_onset_delta import onset_attack_loss

def main():
 torch.set_num_threads(1);spec=importlib.util.spec_from_file_location('trial185',ROOT/'scripts/train-cross-work-v185.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 h,lines,vocab,deltas,events,trace=m.data();folder=ROOT/'training/research-archives/cross-work-v185';checks=[]
 for seed in (17,29):
  torch.manual_seed(seed);template=VisibleCurrentModel(len(vocab['durations']),len(vocab['waits']),len(deltas),True)
  parent=torch.load(ROOT/f'training/research-archives/visible-current-v183/visible_current-{seed}-1536.pt',weights_only=False);expanded=m.expanded(parent,template)
  for key,value in parent['model'].items():
   now=expanded['model'][key];assert torch.equal(value,now if value.shape==now.shape else now[:len(value)])
  for idx,state in parent['optimizer']['state'].items():
   for key,value in state.items():
    now=expanded['optimizer']['state'][idx][key]
    assert torch.equal(value,now if value.shape==now.shape else now[:len(value)])
    if value.shape!=now.shape:assert torch.count_nonzero(now[len(value):])==0
  gen=torch.Generator().manual_seed(seed+185000);schedule=[]
  for _ in range(256):
   op=torch.randint(len(lines[0]['rows']),(64,),generator=gen).tolist();line=int(torch.randint(1,5,(1,),generator=gen));bach=torch.randint(len(lines[line]['rows']),(32,),generator=gen).tolist();schedule.append((op,line,bach))
  for arm in ('op50_only','two_works'):
   name=f'{arm}-{seed}';saved=torch.load(folder/(name+'-1664.pt'),weights_only=False);final=torch.load(folder/(name+'-1792.pt'),weights_only=False)
   model=copy.deepcopy(template);model.load_state_dict(saved['model']);opt=torch.optim.AdamW(model.parameters(),lr=.001);opt.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['rng'])
   for op,line,bach in schedule[128:]:
    model.train();opt.zero_grad()
    if arm=='op50_only':loss=onset_attack_loss(m.query(model,lines[0],op),m.labels(lines[0],op))
    else:loss=.5*(onset_attack_loss(m.query(model,lines[0],op[:32]),m.labels(lines[0],op[:32]))+onset_attack_loss(m.query(model,lines[line],bach),m.labels(lines[line],bach)))
    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
   assert all(torch.equal(v,final['model'][k]) for k,v in model.state_dict().items())
   for idx,state in opt.state_dict()['state'].items():
    for key,value in state.items():assert torch.equal(value,final['optimizer']['state'][idx][key])
   assert torch.equal(torch.get_rng_state(),final['rng'])
   model.eval();raw,summary=h.feedback(model,lines[0]['rows'],vocab,deltas,events,trace)
   assert raw==json.loads(gzip.decompress((folder/(name+'-feedback.json.gz')).read_bytes()))
   assert summary==json.loads((folder/(name+'.json')).read_text())['op50_reused_feedback']
   checks.append(dict(seed=seed,arm=arm,bitexact_optimizer_updates_replayed=128,raw_160_step_probes_replayed=len(raw),old_head_rows_and_adam_moments_preserved=True))
   print(checks[-1],flush=True)
 m.write(ROOT/'training/reports/cross-work-v185-verification.json',dict(checks=checks,verification_optimizer_updates=512,saved_weights_changed=False,scope='Verification replays only; not extra trained candidates, heldout testing, aesthetic approval or latency certification.'))
if __name__=='__main__':main()
