#!/usr/bin/env python3
"""Retain every paired coverage outcome and verify final weight provenance."""
import hashlib,json,statistics,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
ROOT=Path(__file__).resolve().parent.parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=ROOT/'training/reports/native-context-v48-evaluation.json';r=json.loads(p.read_text());pairs=[];checks=[]
 for seed in (42,43,44):
  result=dict(seed=seed)
  for e in (x for x in r['results'] if x['seed']==seed):
   arm=e['arm'];path=ROOT/f'training/runs/native-context-v48/{seed}-{arm}.pt';state=torch.load(path,weights_only=True)
   assert sha(path)==e['checkpoint_sha256'] and state['updates']==128 and state['seed']==seed and state['arm']==arm
   assert state['initial_sha256']==e['initial_sha256']==sha(ROOT/f'training/runs/expanded-repertoire-v46/{seed}-expanded.pt')
   assert state['protocol_sha256']==r['protocol_sha256']==sha(ROOT/'training/NATIVE-CONTEXT-COVERAGE-PERSONAL-V48.md')
   assert sum(e['source_sample_counts'].values())==128*96
   if arm=='native_context':assert set(e['source_sample_counts'].values())=={1536}
   checks.append(dict(seed=seed,arm=arm,checkpoint_sha256=sha(path),updates=128))
   same=[x['result']['pattern']['attack_order']['same_pitch'] for x in e['new_raw']];alt=[x['result']['pattern']['attack_order']['alternating_pitch'] for x in e['new_raw']]
   result[arm]=dict(one_note=e['observed_one_note_context'],context1_pitch=e['new_validation'].get('context:1'),new_validation_nll=e['new_validation']['macro_style_pitch_nll'],old_validation_nll=e['old_validation']['macro_style_pitch_nll'],new_validation_accuracy=e['new_validation']['macro_style_pitch_accuracy'],same24=sum(v==24 for v in same),same_ge8=sum(v>=8 for v in same),alternating_ge8=sum(v>=8 for v in alt),contexts=len(same))
  pairs.append(result)
 assert len(checks)==6 and r['optimizer_updates']==sum(x['updates'] for x in checks)
 summary=dict(paired_results=pairs,checkpoints=checks,optimizer_updates=768,new_test_sealed=r['new_test_sealed'],installed_in_desktop=False,music_quality_verified=False,scope='Small128step actual-native-context coverage test. Same30reused validation prompts, not90independent works. Not a universal statement that context training can never help. Full musicality/loop fix not certified.')
 (ROOT/'training/reports/native-context-v48-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 for x in pairs:
  print(x['seed'],[(a,round(x[a]['one_note']['top1_repeat_rate'],4),x[a]['same24'],round(x[a]['new_validation_nll'],4)) for a in ('control','native_context')])
if __name__=='__main__':main()
