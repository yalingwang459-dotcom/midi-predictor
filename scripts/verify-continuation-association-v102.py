#!/usr/bin/env python3
"""Independently reload all eight new snapshots and replay fixed raw cases."""
import gzip,importlib.util,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.contrastive_written_attack import ContrastiveWrittenModel
ROOT=Path(__file__).resolve().parents[1]
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);r=json.loads((ROOT/'training/reports/continuation-association-v102-training.json').read_text());assert r['complete'];p=r['protocol'];spec=importlib.util.spec_from_file_location('v99',ROOT/'scripts/continue-source-learning-v99.py');v99=importlib.util.module_from_spec(spec);spec.loader.exec_module(v99);pilot=v99.load_pilot();base=pilot.load_base();rows=[]
 for name in ['spacing-events-v90','division-sources-v96']:rows.extend(json.loads(s) for s in gzip.decompress((ROOT/f'training/research-archives/{name}/review-records.jsonl.gz').read_bytes()).splitlines())
 views,timings,states,hashes=pilot.prepare(rows,base);assert hashes==p['source_hashes'];lookup={(x['canonical_work'],x['source_line'],x['source_target_event_index']):i for i,x in enumerate(rows)};roster=[lookup[x['canonical_work'],x['source_line'],x['source_target_event_index']] for x in p['roster']];checks=[]
 for arm in r['results']:
  for point in arm['learning_curve'][1:]:
   m=ContrastiveWrittenModel(len(p['durations']),len(p['waits']));m.load_state_dict(load_file(str(ROOT/point['weight_path'])));m.eval()
   for case_index in [0,10,20]:
    i=roster[case_index];actual=base.rollout(m,rows[i],timings[i],states[i],p['durations'],p['waits'],True);expected=point['rollouts'][case_index];assert all(actual[k]==expected[k] for k in actual);checks.append(dict(seed=arm['seed'],variant=arm['variant'],updates=point['updates'],roster_index=case_index,exact=True))
 out=dict(all_checks_passed=True,raw_saved_weight_replays=checks,replay_count=len(checks));(ROOT/'training/reports/continuation-association-v102-verification.json').write_text(json.dumps(out,indent=2)+'\n');print('Verified',len(checks),'saved-weight raw rollouts')
if __name__=='__main__':main()
