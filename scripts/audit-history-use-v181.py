#!/usr/bin/env python3
"""Fixed-weight sensitivity on true source and own generated histories, separated."""
import gzip,hashlib,importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.history_sensitivity import reset_history_queries,embedded_past_gradient
from training.persistent_attack_memory import PersistentAttackModel,completed_features
from training.past_duration_timeline import duration_history,append_duration_generated
from fractions import Fraction as Q
LENGTHS=[1,2,4,8,16,32,64,128]

def compare(full,short,eligible):
 p=full[0].softmax(-1);q=short[0].softmax(-1);n=int(eligible.sum())
 return dict(eligible=n,pitch_argmax_changes=int(((p.argmax(-1)!=q.argmax(-1))&eligible).sum()),head_argmax_changes=[int(((a.argmax(-1)!=b.argmax(-1))&eligible).sum()) for a,b in zip(full,short)],mean_pitch_total_variation=float((p-q).abs().sum(-1)[eligible].mean()/2) if n else None,max_abs_pitch_logit_change=float((full[0]-short[0]).abs()[eligible].max()) if n else None)
def main():
 torch.set_num_threads(1);spec=importlib.util.spec_from_file_location('audit181',ROOT/'scripts/train-persistent-memory-v180.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);old,parent,rows,vocab,deltas,events,trace,timeline,b,seq=h.data();folder=ROOT/'training/research-archives/history-use-v181';folder.mkdir(exist_ok=True);pp=ROOT/'training/reports/history-use-v181-protocol.json';protocol=dict(date='2026-11-14',models={str(seed):parent.sha(ROOT/f'training/research-archives/persistent-memory-v180/persistent-{seed}-1280.pt') for seed in (17,29)},lengths=LENGTHS,source_queries='ALL851true source histories; NLL/gold comparisons ONLYhere',generated_queries='ALL20preserved free probes, fixed steps0/8/24/64/96/128/159when available; no replacement of early-stop missing cases',source_gradient_indices=[128,256,400,600,800],generated_gradient_step=64,boundary='Reset earlier recurrent state but preserve exact lastLobserved embeddings, including entering inter-onset observation. Lcounts current attack. This is NOTnative-window rebatching, not an output policy.',optimizer_updates=0,promoted=False)
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:parent.write(pp,protocol)
 results=[];generated_records=[]
 for seed in (17,29):
  model=PersistentAttackModel(len(vocab['durations']),len(vocab['waits']),len(deltas));model.load_state_dict(torch.load(ROOT/f'training/research-archives/persistent-memory-v180/persistent-{seed}-1280.pt',weights_only=False)['model']);model.eval();source=[]
  with torch.no_grad():
   full=model.queries(seq,list(range(851)))
   for length in LENGTHS:
    short=reset_history_queries(model,seq,list(range(851)),length);eligible=torch.arange(851)>=length;stats=compare(full,short,eligible);gold=b['labels'][:,0];stats.update(retained_events=length,full_correct=int(((full[0].argmax(-1)==gold)&eligible).sum()),reset_correct=int(((short[0].argmax(-1)==gold)&eligible).sum()),mean_gold_nll_change=float((torch.nn.functional.cross_entropy(short[0],gold,reduction='none')-torch.nn.functional.cross_entropy(full[0],gold,reduction='none'))[eligible].mean()));source.append(stats)
  gradients=[dict(source_index=i,target_kind='true_source_pitch',**embedded_past_gradient(model,seq,i,int(b['labels'][i,0]))) for i in protocol['source_gradient_indices']]
  raw_path=ROOT/f'training/research-archives/persistent-memory-v180/persistent-{seed}-feedback.json.gz';raw=json.loads(gzip.decompress(raw_path.read_bytes()));case_results=[]
  for case in raw:
   index=case['candidate_index'];at=trace[rows[index]['source_current_index']];moment=lambda e:(Q(e['onset_quarters']),Q(e['grace_offset_quarters']));history=duration_history([e for e in events if moment(e)<=moment(at)]);selected=0;gradient=None;records=[]
   with torch.no_grad():cache,z=model.cache_init(history)
   for step,decision in enumerate(case['decisions']):
    assert [int(head[0].argmax()) for head in z]==decision['raw_classes']
    if step in (0,8,24,64,96,128,159):
     s=completed_features(history)
     with torch.no_grad():
      native=model.queries(s,[len(history)-1]);assert all(torch.allclose(a,c,atol=2e-6,rtol=2e-6) for a,c in zip(z,native));r=[]
      for length in LENGTHS:
       if len(history)<=length:continue
       short=reset_history_queries(model,s,[len(history)-1],length);r.append(dict(retained_events=length,**compare(z,short,torch.ones(1,dtype=torch.bool))))
     records.append(dict(step=step,history_attacks=len(history),comparisons=r));selected+=1
     if step==64:gradient=dict(target_kind='own_full_model_predicted_pitch_NOTsourcegold',**embedded_past_gradient(model,s,len(history)-1,decision['raw_classes'][0]))
    candidate=decision.get('candidate')
    if candidate is None or candidate['onset_quarters'] is None:break
    event=append_duration_generated([cache['event']],candidate)[-1];history.append(event)
    with torch.no_grad():cache,z=model.cache_advance(cache,event)
   case_results.append(dict(candidate_index=index,selected_queries=selected,gradient_step64=gradient,comparisons=records));generated_records.append(dict(seed=seed,**case_results[-1]))
  results.append(dict(seed=seed,true_source_ablation=source,true_source_gradients=gradients,generated_selected_queries=sum(x['selected_queries'] for x in case_results),missing_generated_gradient64_cases=sum(x['gradient_step64'] is None for x in case_results)))
 blob=gzip.compress(json.dumps(generated_records,separators=(',',':')).encode(),mtime=0);(folder/'generated-comparisons.json.gz').write_bytes(blob);report=dict(protocol_sha256=parent.sha(pp),results=results,generated_archive_sha256=hashlib.sha256(blob).hexdigest(),optimizer_updates=0,installed=False,promoted=False,limits='Fixed-weight reset and local gradients can be out-of-training-distribution diagnostics, not proof of unique causation or musical significance. Entering interval retained; no original successors used as gold on generated states. One TRAINwork and reused probes, no generalization estimate.');parent.write(ROOT/'training/reports/history-use-v181.json',report);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
