#!/usr/bin/env python3
"""Reconstruct ABA pools/exposures, replay final updates and raw continuations."""
import gzip,importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.visible_current_note import VisibleCurrentModel
def main():
 torch.set_num_threads(1);s=importlib.util.spec_from_file_location('trial189',ROOT/'scripts/train-aba-replay-v189.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);h,lines,vocab,deltas,events,trace=m.data();writer=m.helper().helper();folder=ROOT/'training/research-archives/aba-replay-v189';protocol=json.loads((ROOT/'training/reports/aba-replay-v189-protocol.json').read_text());checks=[];extensions=exits=0
 for line in lines:
  p=line['seq']['pitch'].tolist();indices=[i for i in range(len(line['rows'])) if i>=2 and p[i]==p[i-2] and p[i]!=p[i-1]];assert indices==protocol['pool_indices'][line['line']]
  for i in indices:
   if line['rows'][i]['target']['pitch']==p[i-1]:extensions+=1
   else:exits+=1
 assert (exits,extensions)==(757,119)
 for seed in protocol['seeds']:
  schedule=m.schedule(seed,lines);exposures=[0]*7;shared_queries=0
  for request in schedule:
   assert len(request)==4
   for index,common,normal,targeted in request:
    assert len(common)==len(normal)==len(targeted)==8;assert all(0<=i<len(lines[index]['rows']) for i in common+normal);assert all(i in protocol['pool_indices'][lines[index]['line']] for i in targeted);exposures[index]+=16;shared_queries+=8
  assert exposures[0]==sum(exposures[1:5])==exposures[5]==exposures[6]==4096 and shared_queries==8192
  initial=[]
  for arm in protocol['arms']:
   name=f'{arm}-{seed}';saved=torch.load(folder/(name+'-2176.pt'),weights_only=False);final=torch.load(folder/(name+'-2304.pt'),weights_only=False);initial.append(saved['curve'][0]);model=VisibleCurrentModel(len(vocab['durations']),len(vocab['waits']),len(deltas),True);model.load_state_dict(saved['model']);opt=torch.optim.AdamW(model.parameters(),lr=.001);opt.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['rng'])
   for request in schedule[128:]:
    model.train();opt.zero_grad();loss=m.loss_for(model,arm,lines,request);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
   assert all(torch.equal(value,final['model'][key]) for key,value in model.state_dict().items())
   for idx,state in opt.state_dict()['state'].items():
    for key,value in state.items():assert torch.equal(value,final['optimizer']['state'][idx][key])
   assert torch.equal(torch.get_rng_state(),final['rng']);model.eval();raw,summary=h.feedback(model,lines[0]['rows'],vocab,deltas,events,trace);assert raw==json.loads(gzip.decompress((folder/(name+'-feedback.json.gz')).read_bytes()));assert summary==json.loads((folder/(name+'.json')).read_text())['op50_reused_feedback']
   for point in final['curve']:
    assert 0<=point['metrics']['real_exit_exact_pitch']<=757 and 0<=point['metrics']['genuine_extension_exact_pitch']<=119
   result=dict(seed=seed,arm=arm,bitexact_optimizer_updates_replayed=128,raw_probes_replayed=len(raw),per_work_queries=4096,shared_query_ids_between_arms=8192);checks.append(result);print(result,flush=True)
  assert initial[0]==initial[1]
 writer.write(ROOT/'training/reports/aba-replay-v189-verification.json',dict(checks=checks,pool_exits=exits,pool_genuine_extensions=extensions,verification_updates=512,weights_changed=False,scope='Verification, not new fitted candidates or listening approval. Source pool membership/history-only selection, per-work counts, shared queries and final optimizer halves checked.'))
if __name__=='__main__':main()
