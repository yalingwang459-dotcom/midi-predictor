#!/usr/bin/env python3
"""Independently recompute saved-logit scores and source label coverage."""
import gzip,hashlib,json,math
from fractions import Fraction as Q
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 report=json.loads((ROOT/'training/reports/development-v191.json').read_text());protocol=json.loads((ROOT/'training/reports/observed-progress-v191-protocol.json').read_text());out=ROOT/'training/research-archives/observed-progress-v191'
 source=json.loads(gzip.decompress((ROOT/'training/research-archives/cross-composer-v186/candidates.json.gz').read_bytes()));line=next(x for x in source if x['split']=='development');rows=line['rows'];checks=[]
 for result in report['results']:
  path=out/f"{result['arm']}-{result['seed']}-grieg-queries.json.gz";assert sha(path)==result['raw_sha256'];raw=json.loads(gzip.decompress(path.read_bytes()))
  for i,row in enumerate(rows):
   expected=[row['target']['pitch']-row['observed'][-1]['pitch']+127,int(row['target']['role']=='grace_attack')]
   assert raw['labels'][i][:2]==expected and raw['label_mask'][i][:2]==[True,True]
   timing=row['target_timing'];values=[row['target']['notated_total_tied_duration_quarters'],None if timing is None else timing['intervening_notated_silence_quarters'],None if timing is None else timing['next_attack_onset_delta_quarters']]
   for k,(v,name) in enumerate(zip(values,('durations','waits','deltas')),2):
    vocab=list(map(Q,protocol[name]));known=v is not None and Q(v) in vocab;assert raw['label_mask'][i][k]==known
    if known:assert raw['labels'][i][k]==vocab.index(Q(v))
  for k,head in enumerate(raw['logits']):
   count=correct=0;loss=0.
   for i,scores in enumerate(head):
    prediction=max(range(len(scores)),key=scores.__getitem__);assert prediction==raw['predicted_classes'][i][k]
    if raw['label_mask'][i][k]:
     count+=1;label=raw['labels'][i][k];correct+=prediction==label;maximum=max(scores);loss+=maximum+math.log(sum(math.exp(x-maximum) for x in scores))-scores[label]
   metric=result['heads'][k];assert count==metric['covered'];assert abs(correct/count-metric['accuracy'])<1e-6;assert abs(loss/count-metric['cross_entropy'])<2e-6
  checkpoint=ROOT/f"training/research-archives/observed-progress-v191/{result['arm']}-{result['seed']}-2304.pt";assert sha(checkpoint)==result['checkpoint_sha256']
  checks.append(dict(seed=result['seed'],arm=result['arm'],source_labels_verified=len(rows),heads_recomputed=5,checkpoint_unchanged=True))
 (ROOT/'training/reports/development-v191-verification.json').write_text(json.dumps(dict(checks=checks,optimizer_updates=0,scope='Independent source-label/mask and saved-logit score arithmetic, no new fitted model.'),indent=2)+'\n')
 print(checks)
if __name__=='__main__':main()
