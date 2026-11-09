#!/usr/bin/env python3
"""Cold saved-weight replays on fixed prefixes; no optimizer."""
import gzip,hashlib,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.grace_notation import encode_written_events
from training.observed_meter import timing_trace
from training.wider_register_model import WiderRegisterModel
from training.register_written_attack import rollout
from training.attack_rollout_diagnostics import diagnose

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);base=ROOT/'training/evaluation-reserved/fresh-melodies-v112';manifest=json.loads((base/'model-manifest.json').read_text());report=json.loads((ROOT/'training/reports/fresh-heldout-v112-evaluation.json').read_text());assert report['manifest_sha256']==sha(base/'model-manifest.json')
 for path,digest in manifest['inputs'].items():assert sha(ROOT/path)==digest
 rows=[json.loads(s) for s in gzip.decompress((ROOT/'training/research-archives/fresh-heldout-v112/evaluation-records.jsonl.gz').read_bytes()).splitlines()];lines=json.loads((base/'notation-lines.json').read_text())['lines'];roster=json.loads((base/'roster.json').read_text())['roster'];protocol=json.loads((ROOT/'training/reports/horn-expansion-v106-protocol.json').read_text());ds,ws=protocol['durations'],protocol['waits'];replays=[]
 for item in report['results']:
  spec=item['model'];path=ROOT/spec['weight_path'];assert sha(path)==spec['weight_sha256'];model=WiderRegisterModel(len(ds),len(ws),spec['hidden']);model.load_state_dict(load_file(str(path)))
  for result in item['rollouts']:
   for k in [0,15,29]:
    row=rows[roster[k]['record_index']];ts,tr=encode_written_events(lines[row['source_line']]['resolved_events'],include_silence=True);tv,sv,_=timing_trace(ts,tr);p=row['source_previous_event_index'];assert ts[max(0,p-63):p+1]==row['observed'];actual=rollout(model,row,tv[max(0,p-63):p+1],sv[p],ds,ws,True,attacks=result['attacks']);expected=result['cases'][k];assert all(expected[key]==value for key,value in actual.items());assert diagnose(actual['events'])==result['diagnostics'][k];replays.append(dict(model=spec,roster_index=k,attacks=result['attacks'],exact=True))
  assert sha(path)==spec['weight_sha256']
 out=dict(all_checks_passed=True,replays=replays,replay_count=len(replays),all_six_weight_hashes_verified=True,frozen_inputs_unchanged=True,optimizer_updates=0,installed=False);(ROOT/'training/reports/fresh-heldout-v112-model-verification.json').write_text(json.dumps(out,indent=2)+'\n');print('EXACT REPLAYS',len(replays))
if __name__=='__main__':main()
