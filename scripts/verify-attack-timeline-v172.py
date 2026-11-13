#!/usr/bin/env python3
"""Exact source/generated-path representation checks, not trained music tests."""
import gzip,hashlib,json,sys
from fractions import Fraction as Q
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.attack_timeline import source_timeline,timeline_batch,append_generated,TimelineAttackModel
from training.staff_notation_observer import read_staff_export
from training.attack_candidate_batch import candidate_batch
from training.attack_onset_delta import add_onset_labels,onset_attack_loss

def main():
 torch.set_num_threads(1);torch.manual_seed(17);raw=(ROOT/'training/research-archives/attack-examples-v166/candidates.json.gz').read_bytes();vocab=json.loads((ROOT/'training/reports/attack-integration-v167.json').read_text());assert hashlib.sha256(raw).hexdigest()==vocab['source_candidate_sha256'];rows=json.loads(gzip.decompress(raw))['rows'];events=read_staff_export(ROOT/'training/research-archives/principal-execution-v162/op50/principal.tsv')[0][0];timeline=source_timeline(events);assert len(timeline)==852;deltas=json.loads((ROOT/'training/reports/onset-delta-v170.json').read_text())['onset_vocabulary'];histories=[timeline[:i+1] for i in range(851)];b=timeline_batch(histories);known=0;prefixes=0
 key=lambda e:(Q(e['onset_quarters']),Q(e['grace_offset_quarters']))
 # Source written-event indices are used ONLY to cut off already observed data.
 music=sorted([e for e in events if e['kind'] in ('note','rest','skip','multirest')],key=key)
 for i,row in enumerate(rows):
  visible=music[row['source_current_index']];prefix=[e for e in events if key(e)<=key(visible)];assert source_timeline(prefix)==histories[i];prefixes+=1
  if row['target_timing'] is not None:
   generated=append_generated(histories[i],timeline[i+1]);a=timeline_batch([generated]);c=timeline_batch([timeline[:i+2]])
   assert all(torch.equal(a[k],c[k]) for k in ('pitch','role','timing','lengths'));known+=1
 labels=add_onset_labels(candidate_batch(rows,vocab['durations'],vocab['waits']),rows,deltas)
 for k in ('labels','label_mask','onset_labels','onset_mask'):b[k]=labels[k]
 model=TimelineAttackModel(len(vocab['durations']),len(vocab['waits']),len(deltas));before={k:v.clone() for k,v in model.state_dict().items()};z=model(b);loss=onset_attack_loss(z,b);loss.backward();assert torch.isfinite(loss);assert model.rnn.weight_ih_l0.grad[:,-7:].abs().sum()>0;assert all(torch.equal(before[k],v) for k,v in model.state_dict().items())
 report=dict(candidate_sha256=hashlib.sha256(raw).hexdigest(),source_attacks=852,source_visible_prefix_checks=prefixes,gold_next_attack_feedback_tensor_checks=known,features='attack pitch, attack/grace role, log1p observed inter-attack interval and validity bit,5observed meter/phase features',no_duration_or_tie_segmentation_in_inputs=True,unknown_grace_intervals_masked_in_input=True,input_tensor_shape=list(b['timing'].shape),finite_random_preflight_loss=float(loss.detach()),model_forward_calls=1,backward_calls=1,optimizer_updates=0,weights_unchanged=True,training_ready=False,installed=False,limits='GOLDfeedback equivalence tests, not model-generated accuracy. Duration/articulation inputs deliberately removed; information tradeoff untested. Causal source-prefix filtering retains tie marker at observed moment. New randomly initialized architecture; no checkpoint transfer, canonical split admission, training, quality or latency claim.')
 p=ROOT/'training/reports/attack-timeline-v172.json';p.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
