#!/usr/bin/env python3
"""Fifth-head preflight and source-label onset checks; no trained prediction claim."""
import copy,gzip,hashlib,json,sys
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.attack_candidate_batch import candidate_batch
from training.attack_onset_delta import add_onset_labels,OnsetDeltaAttackModel,onset_attack_loss,decode_onset_candidate
from training.typed_attack_clock import observed_clock_batch
from training.staff_notation_observer import read_staff_export
from training.causal_tie_attacks import causal_tie_attacks

def fingerprint(m):
 h=hashlib.sha256()
 for k,v in m.state_dict().items():h.update(k.encode());h.update(v.detach().numpy().tobytes())
 return h.hexdigest()
def main():
 torch.set_num_threads(1);torch.manual_seed(17);raw=(ROOT/'training/research-archives/attack-examples-v166/candidates.json.gz').read_bytes();old=json.loads((ROOT/'training/reports/attack-integration-v167.json').read_text());assert hashlib.sha256(raw).hexdigest()==old['source_candidate_sha256'];rows=json.loads(gzip.decompress(raw))['rows'];deltas=sorted({r['target_timing']['next_attack_onset_delta_quarters'] for r in rows if r['target_timing'] is not None},key=Q);b=add_onset_labels(candidate_batch(rows,old['durations'],old['waits']),rows,deltas);events=read_staff_export(ROOT/'training/research-archives/principal-execution-v162/op50/principal.tsv')[0][0];trace=causal_tie_attacks(events)['trace'];b['observed_clock']=observed_clock_batch(rows,trace)
 model=OnsetDeltaAttackModel(len(old['durations']),len(old['waits']),len(deltas));before=fingerprint(model);z=model(b);z[4].retain_grad();loss=onset_attack_loss(z,b);loss.backward();assert torch.isfinite(loss);assert torch.count_nonzero(z[4].grad[~b['onset_mask']])==0;assert torch.count_nonzero(z[4].grad[b['onset_mask']])>0
 changed=copy.deepcopy(b);changed['onset_labels'].zero_();changed['onset_mask'].fill_(False)
 with torch.no_grad():assert all(torch.equal(a,c) for a,c in zip(z,model(changed)))
 ties={(e['onset_quarters'],e['grace_offset_quarters']) for e in events if e['kind']=='tie'};status=Counter();checks=0;tie_checks=0
 for i,row in enumerate(rows):
  current=trace[row['source_current_index']];pending=(current['onset_quarters'],current['grace_offset_quarters']) in ties
  state=dict(pitch=current['pitch_midi'],is_grace=current['is_grace'],pending_tie=pending,onset_quarters=current['onset_quarters'],written_duration_quarters=current['duration_quarters'])
  # Roundtrip GOLD source classes, not random model argmax or model accuracy.
  result=decode_onset_candidate(b['labels'][i].tolist()+[int(b['onset_labels'][i])],state,old['durations'],old['waits'],deltas);status[result['timing_status']]+=1
  if b['onset_mask'][i]:
   assert Q(result['onset_quarters'])==Q(trace[row['source_target_index']]['onset_quarters']);checks+=1;tie_checks+=int(pending)
  else:assert result['onset_quarters'] is None
 assert checks==815 and tie_checks==15;assert before==fingerprint(model)
 report=dict(candidate_sha256=hashlib.sha256(raw).hexdigest(),rows=851,onset_vocabulary=deltas,known_onset_labels=815,unknown_onset_labels=36,source_label_onset_roundtrips=checks,current_outgoing_tie_roundtrips=tie_checks,decoder_statuses=dict(status),onset_logit_shape=list(z[4].shape),masked_onset_gradients_zero=True,known_onset_gradients_nonzero=True,labels_and_masks_forward_independent=True,finite_preflight_loss=float(loss.detach()),weights_unchanged=True,state_sha256=before,model_forward_calls=2,backward_calls=1,optimizer_updates=0,training_ready=False,installed=False,limits='GOLD source-label roundtrip and random-model gradient preflight, not prediction accuracy, free rollout, musicity, source admission or latency certification. Predicted onset/silence/duration may disagree; no output repairs.')
 (ROOT/'training/reports/onset-delta-v170.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
