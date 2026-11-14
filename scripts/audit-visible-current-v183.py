#!/usr/bin/env python3
"""Check active visible metadata and cached own-history inference at fixed weights."""
import gzip,importlib.util,json,sys
from fractions import Fraction as Q
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.visible_current_note import VisibleCurrentModel,visible_history,visible_vector
from training.persistent_attack_memory import completed_features
from training.past_duration_timeline import append_duration_generated

def main():
 torch.set_num_threads(1);spec=importlib.util.spec_from_file_location('audit183',ROOT/'scripts/train-visible-current-v183.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);old,parent,rows,vocab,deltas,events,trace,full,b,seq,metadata=h.data();report=json.loads((ROOT/'training/reports/visible-current-v183.json').read_text());results=[];native_checks=0;raw_checks=0
 for seed in (17,29):
  folder=ROOT/'training/research-archives/visible-current-v183';control=torch.load(folder/f'control-{seed}-1536.pt',weights_only=False);assert torch.count_nonzero(control['model']['rnn.weight_ih_l0'][:,-2:])==0
  run=next(r for r in report['results'] if r['arm']=='visible_current' and r['seed']==seed);model=VisibleCurrentModel(len(vocab['durations']),len(vocab['waits']),len(deltas),True);checkpoint=folder/f'visible_current-{seed}-1536.pt';assert parent.sha(checkpoint)==run['final_checkpoint_sha256'];model.load_state_dict(torch.load(checkpoint,weights_only=False)['model']);model.eval();norm=float(model.rnn.weight_ih_l0[:,-2:].detach().norm());assert norm>0
  with torch.no_grad():
   enabled=model.queries(seq,list(range(851)),metadata);model.enabled=False;ablated=model.queries(seq,list(range(851)),metadata);model.enabled=True
  changes=[int((a.argmax(-1)!=c.argmax(-1)).sum()) for a,c in zip(enabled,ablated)];raw_path=folder/f'visible_current-{seed}-feedback.json.gz';assert parent.sha(raw_path)==run['feedback_sha256'];raw=json.loads(gzip.decompress(raw_path.read_bytes()))
  for case in raw:
   i=case['candidate_index'];at=trace[rows[i]['source_current_index']];key=lambda e:(Q(e['onset_quarters']),Q(e['grace_offset_quarters']));history=visible_history([e for e in events if key(e)<=key(at)])
   with torch.no_grad():
    cache,z=model.cache_init(history)
    for step,decision in enumerate(case['decisions']):
     assert [int(head[0].argmax()) for head in z]==decision['raw_classes'];raw_checks+=1
     if step%40==0:
      s=completed_features(history);v=torch.tensor([visible_vector(e) for e in history]);native=model.queries(s,[len(history)-1],v);assert all(torch.allclose(a,c,atol=2e-6,rtol=2e-6) for a,c in zip(z,native));native_checks+=1
     candidate=decision.get('candidate')
     if candidate is None or candidate['onset_quarters'] is None:break
     event=append_duration_generated([cache['event']],candidate)[-1];event.update(visible_local_duration_quarters=candidate['notated_duration_quarters'],visible_outgoing_tie=False);history.append(event);cache,z=model.cache_advance(cache,event)
  results.append(dict(seed=seed,new_query_column_weight_norm=norm,same_train_argmax_changes_when_fields_ablated=changes))
 parent.write(ROOT/'training/reports/visible-current-v183-effect-verification.json',dict(results=results,control_columns_exact_zero=True,raw_generated_decisions_replayed=raw_checks,own_generated_prefix_native_cache_checks=native_checks,generated_metadata_from_own_predicted_flat_notes_only=True,optimizer_updates=0,scope='Fixed-weight input ablation/source and own-history equivalence diagnostics only, not heldout efficacy or musicity. No source labels assigned after generation diverges.'));print('Current metadata active; raw and native cache checks',raw_checks,native_checks)
if __name__=='__main__':main()
