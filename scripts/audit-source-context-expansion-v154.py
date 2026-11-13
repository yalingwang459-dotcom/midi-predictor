#!/usr/bin/env python3
"""Read-only source-support and generated-run comparison, not fabricated targets."""
import gzip,json
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def run(p):
 n=0
 for x in reversed(p):
  if x!=p[-1]:break
  n+=1
 return n

def main():
 items=json.loads(gzip.decompress((ROOT/'training/research-archives/source-contexts-v153/candidates.json.gz').read_bytes()));source=defaultdict(Counter)
 for item in items:
  for r in item['candidate']['contexts']:
   if r['target'] is None:continue
   pitches=[t['pitch'] for t in r['input']['observed'] if t['pitch'] is not None];k=run(pitches);source[k]['positions']+=1;source[k]['repeat_target']+=r['target']['pitch']==pitches[-1];source[k]['different_target']+=r['target']['pitch']!=pitches[-1]
 report=json.loads((ROOT/'training/reports/source-context-expansion-v154-training.json').read_text());assert report['complete'];cases=[]
 for arm in report['results']:
  for cohort in ['cases96','cold_cases96']:
   for index,c in enumerate(arm[cohort]):
    pitches=[e['pitch'] for e in c['events']];onset=next((i for i in range(len(pitches)-23) if len(set(pitches[i:i+24]))==1),None)
    if onset is not None:cases.append(dict(seed=arm['seed'],arm=arm['arm'],cohort=cohort,case_index=index,first_same24_start_attack=onset,repeat_pitch=pitches[onset],first_same24_exceeds_added_source_tail_support=24>max(source)))
 out=dict(added_source_tail_counts={str(k):dict(v) for k,v in sorted(source.items())},max_added_source_equal_tail=max(source),generated_same24_cases=cases,scope='Source-only observed input-tail support, not a causal proof or evidence that 24-repeat synthetic contexts can be assigned a source exit label. Other prior TRAIN contains legitimate repeat witnesses. No runtime cap or model query.',models_queried=0,optimizer_updates=0)
 (ROOT/'training/reports/source-context-expansion-v154-support-audit.json').write_text(json.dumps(out,indent=2)+'\n');print('Added-source max equal tail',max(source));print('Source equal-tail exposures',dict(source));print('Generated same24 cases',len(cases))
if __name__=='__main__':main()
