#!/usr/bin/env python3
"""Untrained deterministic free-running integration probes, not quality evaluation."""
import gzip,hashlib,json,sys
from collections import Counter
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.attack_onset_delta import OnsetDeltaAttackModel
from training.typed_attack_rollout import rollout
from training.typed_attack_clock import observed_clock_batch
from training.staff_notation_observer import read_staff_export
from training.causal_tie_attacks import causal_tie_attacks

def main():
 torch.set_num_threads(1);raw=(ROOT/'training/research-archives/attack-examples-v166/candidates.json.gz').read_bytes();prior=json.loads((ROOT/'training/reports/attack-integration-v167.json').read_text());assert hashlib.sha256(raw).hexdigest()==prior['source_candidate_sha256'];rows=json.loads(gzip.decompress(raw))['rows'];deltas=json.loads((ROOT/'training/reports/onset-delta-v170.json').read_text())['onset_vocabulary'];events=read_staff_export(ROOT/'training/research-archives/principal-execution-v162/op50/principal.tsv')[0][0];trace=causal_tie_attacks(events)['trace'];ties={(e['onset_quarters'],e['grace_offset_quarters']) for e in events if e['kind']=='tie'};results=[];ids=[0,1,8,32,64,128,256,400,600,800]
 for seed in (17,29):
  torch.manual_seed(seed);model=OnsetDeltaAttackModel(len(prior['durations']),len(prior['waits']),len(deltas));before={k:v.clone() for k,v in model.state_dict().items()}
  for i in ids:
   row=rows[i];event=trace[row['source_current_index']];state=dict(pitch=event['pitch_midi'],is_grace=event['is_grace'],pending_tie=(event['onset_quarters'],event['grace_offset_quarters']) in ties,onset_quarters=event['onset_quarters'],written_duration_quarters=event['duration_quarters'],bar_position_quarters=event['bar_position_quarters']);clock=observed_clock_batch([row],trace)[0,:len(row['observed'])].tolist();result=rollout(model,row['observed'],clock,state,event['meter'],prior['durations'],prior['waits'],deltas,96);results.append(dict(seed=seed,candidate_index=i,**result))
  assert all(torch.equal(before[k],v) for k,v in model.state_dict().items())
 folder=ROOT/'training/research-archives/typed-rollout-v171';folder.mkdir(exist_ok=True);payload=gzip.compress(json.dumps(results,separators=(',',':')).encode(),mtime=0);(folder/'raw-rollouts.json.gz').write_bytes(payload)
 report=dict(candidate_sha256=hashlib.sha256(raw).hexdigest(),probe_indices=ids,seeds=[17,29],horizon=96,probes=len(results),stop_counts=dict(Counter(r['stop'] for r in results)),generated_candidates=sum(len(r['events']) for r in results),raw_decisions=sum(len(r['diagnostics']) for r in results),overlaps=sum(d.get('overlap',False) for r in results for d in r['diagnostics']),silence_head_disagreements=sum(d.get('silence_head_disagrees',False) for r in results for d in r['diagnostics']),rollout_sha256=hashlib.sha256(payload).hexdigest(),weights_unchanged=True,optimizer_updates=0,training_ready=False,installed=False,limits='Random models on reused source contexts, not trained predictions or independent quality evaluation. Unsupported grace/out-of-MIDI results exposed; no repair. Generated total-duration flat notes differ from source tie-head segmentation; no context-distribution equivalence claim.')
 p=ROOT/'training/reports/typed-rollout-v171.json'
 if '--verify' in sys.argv:assert json.loads(p.read_text())==report
 else:p.write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
