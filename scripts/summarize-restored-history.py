#!/usr/bin/env python3
"""Paired history outcomes and saved checkpoint/target-stream integrity."""
import hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
ROOT=Path(__file__).resolve().parent.parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def patterns(values):
 same=[v['result']['pattern']['attack_order']['same_pitch'] for v in values];alt=[v['result']['pattern']['attack_order']['alternating_pitch'] for v in values]
 return dict(contexts=len(values),same24=sum(v==24 for v in same),same_ge8=sum(v>=8 for v in same),alternating_ge8=sum(v>=8 for v in alt),maximum_same=max(same),maximum_alternating=max(alt))
def main():
 r=json.loads((ROOT/'training/reports/restored-history-v52-evaluation.json').read_text());pairs=[];checks=[]
 for seed in (42,43,44):
  entry=dict(seed=seed);streams=[]
  for e in [v for v in r['results'] if v['seed']==seed]:
   arm=e['arm'];p=ROOT/f'training/runs/restored-history-v52/{seed}-{arm}.pt';state=torch.load(p,weights_only=True);assert sha(p)==e['checkpoint_sha256'] and state['seed']==seed and state['arm']==arm and state['updates']==128
   assert state['initial_sha256']==e['initial_sha256']==sha(ROOT/f'training/runs/expanded-repertoire-v46/{seed}-expanded.pt');assert state['protocol_sha256']==r['protocol_sha256']==sha(ROOT/'training/RESTORED-HISTORY-PERSONAL-V52.md');streams.append(e['sampled_target_digest']);checks.append(dict(seed=seed,arm=arm,checkpoint_sha256=sha(p),updates=128))
   entry[arm]=dict(legacy_input_nll=e['new_validation_legacy']['macro_style_pitch_nll'],restored_input_nll=e['new_validation_restored']['macro_style_pitch_nll'],legacy_input_accuracy=e['new_validation_legacy']['macro_style_pitch_accuracy'],restored_input_accuracy=e['new_validation_restored']['macro_style_pitch_accuracy'],old_validation_nll=e['old_validation']['macro_style_pitch_nll'],raw_legacy=patterns(e['raw_legacy']),raw_restored=patterns(e['raw_restored']),selected_new_rows_with_extension=e['selected_new_rows_with_extension'])
  assert len(streams)==2 and streams[0]==streams[1];pairs.append(entry)
 assert len(checks)==6
 summary=dict(paired_results=pairs,checkpoints=checks,optimizer_updates=768,same_target_streams_verified=True,new_validation_subset_size=768,rollout_contexts=18,new_test_sealed=True,installed_in_desktop=False,music_quality_verified=False,scope='Fixed small representation pilot, source-selected extended-history prompts. Same18contexts reused across arms/seeds, not54independent works. Context extension also changes ordinal positions and first-boundary features; not isolated pure memory causality. No listener acceptability claim, no hyperparameter selection or production promotion.')
 (ROOT/'training/reports/restored-history-v52-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 for e in pairs:print(json.dumps(e))
if __name__=='__main__':main()
