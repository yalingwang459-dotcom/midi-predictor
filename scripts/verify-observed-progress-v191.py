#!/usr/bin/env python3
"""Replay matched optimizer halves and raw outputs; verify zero control cue."""
import gzip,importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.observed_attack_progress import ObservedProgressModel
def main():
 torch.set_num_threads(1);s=importlib.util.spec_from_file_location('trial191',ROOT/'scripts/train-observed-progress-v191.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);parent=m.helper();writer=parent.helper().helper();h,lines,vocab,deltas,events,trace=m.data();folder=ROOT/'training/research-archives/observed-progress-v191';checks=[]
 for seed in (17,29):
  initial=[]
  for arm in ('control','observed_count'):
   name=f'{arm}-{seed}';saved=torch.load(folder/(name+'-2176.pt'),weights_only=False);final=torch.load(folder/(name+'-2304.pt'),weights_only=False);initial.append(saved['curve'][0]);model=ObservedProgressModel(len(vocab['durations']),len(vocab['waits']),len(deltas),arm=='observed_count');model.load_state_dict(saved['model']);opt=torch.optim.AdamW(model.parameters(),lr=.001);opt.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['rng'])
   for request in parent.schedule(seed,lines)[128:]:
    model.train();opt.zero_grad();loss=parent.loss_for(model,'uniform',lines,request);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
   assert all(torch.equal(v,final['model'][k]) for k,v in model.state_dict().items())
   for i,state in opt.state_dict()['state'].items():
    for k,v in state.items():assert torch.equal(v,final['optimizer']['state'][i][k])
   assert torch.equal(torch.get_rng_state(),final['rng'])
   if arm=='control':
    assert torch.count_nonzero(model.rnn.weight_ih_l0[:,35])==0
    pid=opt.state_dict()['param_groups'][0]['params'][[n for n,_ in model.named_parameters()].index('rnn.weight_ih_l0')]
    for k in ('exp_avg','exp_avg_sq'):assert torch.count_nonzero(opt.state_dict()['state'][pid][k][:,35])==0
   else:assert model.rnn.weight_ih_l0[:,35].norm()>0
   model.eval();raw,summary=h.feedback(model,lines[0]['rows'],vocab,deltas,events,trace);assert raw==json.loads(gzip.decompress((folder/(name+'-feedback.json.gz')).read_bytes()));assert summary==json.loads((folder/(name+'.json')).read_text())['op50_reused_feedback'];record=dict(seed=seed,arm=arm,bitexact_optimizer_updates_replayed=128,raw_probes_replayed=len(raw),progress_column_norm=float(model.rnn.weight_ih_l0[:,35].detach().norm()));checks.append(record);print(record,flush=True)
  assert initial[0]==initial[1]
 writer.write(ROOT/'training/reports/observed-progress-v191-verification.json',dict(checks=checks,verification_updates=512,weights_changed=False,initial_source_metrics_identical=True,scope='Matched exact same source IDs,zero new columns/control gradients,final-half optimizer replay and40rawOp50probes; not listening approval or latency certification.'))
if __name__=='__main__':main()
