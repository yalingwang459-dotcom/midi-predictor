#!/usr/bin/env python3
"""Keep all paired outcomes; structural loop flags do not certify musicality."""
import json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent

def patterns(items):
 out={}
 for source in ('attack_order','touching'):
  same=[a['result']['pattern'][source]['same_pitch'] for a in items];alternate=[a['result']['pattern'][source]['alternating_pitch'] for a in items]
  out[source]=dict(same_ge8=sum(v>=8 for v in same),same_24=sum(v==24 for v in same),same_max=max(same),alternating_ge8=sum(v>=8 for v in alternate),alternating_24=sum(v==24 for v in alternate),alternating_max=max(alternate),contexts=len(items))
 return out

def main():
 path=ROOT/'training/reports/expanded-repertoire-v46-evaluation.json';r=json.loads(path.read_text());paired=[]
 for seed in (42,43,44):
  arms={e['arm']:e for e in r['results'] if e['seed']==seed};entry=dict(seed=seed)
  for arm,e in arms.items():
   entry[arm]=dict(old_validation_nll=e['old_validation']['macro_style_pitch_nll'],new_validation_nll=e['new_validation']['macro_style_pitch_nll'],old_validation_accuracy=e['old_validation']['macro_style_pitch_accuracy'],new_validation_accuracy=e['new_validation']['macro_style_pitch_accuracy'],new_raw=patterns(e['new_raw']),old_raw=patterns(e['old_raw']),unique_new_compositions=e['unique_new_compositions'],new_compositions_by_style=e['new_compositions_by_style'],unique_new_rows=e['unique_new_rows'])
  entry['expanded_minus_control']=dict(new_validation_nll=entry['expanded']['new_validation_nll']-entry['control']['new_validation_nll'],old_validation_nll=entry['expanded']['old_validation_nll']-entry['control']['old_validation_nll'],new_validation_accuracy=entry['expanded']['new_validation_accuracy']-entry['control']['new_validation_accuracy'])
  paired.append(entry)
 summary=dict(reference=dict(old_validation=r['reference']['old_validation'],new_validation=r['reference']['new_validation'],old_raw=patterns(r['reference']['old_raw']),new_raw=patterns(r['reference']['new_raw'])),paired_results=paired,total_optimizer_updates=r['total_optimizer_updates'],new_test_sealed=r['new_test_sealed'],installed_in_desktop=False,music_quality_verified=False,scope='Fixed512step breadth pilot, all3paired seeds.30source-selected newvalidation prompts reused across arms/seeds; count contexts, not90independent works. >=8repetition is a descriptive flag, not a universal bad-music rule. Same source probability does not establish listener acceptability; test untouched.')
 (ROOT/'training/reports/expanded-repertoire-v46-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 for e in paired:
  print(json.dumps(e))
if __name__=='__main__':main()
