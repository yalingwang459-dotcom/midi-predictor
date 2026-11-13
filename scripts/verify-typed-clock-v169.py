#!/usr/bin/env python3
"""Clock integration preflight and source-label decoder roundtrip, no rollout claim."""
import copy,gzip,hashlib,json,sys
from collections import Counter
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.attack_candidate_batch import candidate_batch
from training.causal_tie_attacks import causal_tie_attacks
from training.staff_notation_observer import read_staff_export
from training.typed_attack_clock import observed_clock_batch,ClockTypedAttackModel,decode_candidate
from training.typed_attack_model import masked_attack_loss

def fingerprint(model):
 h=hashlib.sha256()
 for k,v in model.state_dict().items():h.update(k.encode());h.update(v.detach().numpy().tobytes())
 return h.hexdigest()
def main():
 torch.set_num_threads(1);torch.manual_seed(17)
 raw=(ROOT/'training/research-archives/attack-examples-v166/candidates.json.gz').read_bytes();prior=json.loads((ROOT/'training/reports/attack-integration-v167.json').read_text());assert hashlib.sha256(raw).hexdigest()==prior['source_candidate_sha256'];rows=json.loads(gzip.decompress(raw))['rows'];source=ROOT/'training/research-archives/principal-execution-v162/op50/principal.tsv';events=read_staff_export(source)[0][0];trace=causal_tie_attacks(events)['trace'];b=candidate_batch(rows,prior['durations'],prior['waits']);b['observed_clock']=observed_clock_batch(rows,trace);model=ClockTypedAttackModel(len(prior['durations']),len(prior['waits']));before=fingerprint(model);z=model(b);loss=masked_attack_loss(z,b);loss.backward();clock_grad=float(model.rnn.weight_ih_l0.grad[:,-5:].norm());assert clock_grad>0
 # Same random weights with zero clock columns yield exactly the no-clock logits.
 zero=copy.deepcopy(b);zero['observed_clock'].zero_()
 with torch.no_grad():assert all(torch.equal(a,c) for a,c in zip(z,model(zero)))
 ties={(e['onset_quarters'],e['grace_offset_quarters']) for e in events if e['kind']=='tie'};statuses=Counter();onsets=0
 for i,row in enumerate(rows):
  current=trace[row['source_current_index']];state=dict(pitch=current['pitch_midi'],is_grace=current['is_grace'],pending_tie=(current['onset_quarters'],current['grace_offset_quarters']) in ties,onset_quarters=current['onset_quarters'],written_duration_quarters=current['duration_quarters'])
  # GOLD labels roundtrip only; these are NOT model predictions or a quality score.
  candidate=decode_candidate(b['labels'][i].tolist(),state,prior['durations'],prior['waits']);assert candidate['pitch']==row['target']['pitch'];statuses[candidate['timing_status']]+=1
  if candidate['onset_quarters'] is not None:
   from fractions import Fraction
   assert Fraction(candidate['onset_quarters'])==Fraction(trace[row['source_target_index']]['onset_quarters']);onsets+=1
 assert fingerprint(model)==before
 report=dict(candidate_sha256=hashlib.sha256(raw).hexdigest(),rows=851,clock_features=list(b['observed_clock'].shape),clock_weight_gradient_norm=clock_grad,zero_initialized_clock_columns_forward_exact=True,source_label_decoder_pitch_checks=851,source_label_decoder_onset_checks=onsets,decoder_statuses=dict(statuses),finite_backward_loss=float(loss.detach()),weights_unchanged=True,model_state_sha256=before,model_forward_calls=2,backward_calls=1,optimizer_updates=0,training_ready=False,installed=False,limits='Random interface harness and GOLD-label decoder roundtrips, not free generation or model accuracy. Clock input weights zero at initialization; learning not demonstrated. Pending current ties/grace timing remain explicit unknowns. No canonical/split admission, Studio update or latency/musicity claim.')
 (ROOT/'training/reports/typed-clock-v169.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
