#!/usr/bin/env python3
"""Frozen prospective Grieg development queries; never optimize or extend classes."""
import gzip,hashlib,json,sys
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.visible_current_note import visible_history,visible_vector
from training.observed_attack_progress import ObservedProgressModel
from training.persistent_attack_memory import completed_features

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 torch.set_num_threads(1);protocol=json.loads((ROOT/'training/reports/cross-composer-v186-protocol.json').read_text());old=json.loads((ROOT/'training/reports/observed-progress-v191-protocol.json').read_text())
 path=ROOT/'training/research-archives/cross-composer-v186/candidates.json.gz';lines=json.loads(gzip.decompress(path.read_bytes()));dev=[x for x in lines if x['split']=='development'];assert len(dev)==1;line=dev[0];assert line['group'] in protocol['development_groups'] and line['group'] not in protocol['train_groups']
 rows=line['rows'];n=len(rows);history=visible_history(line['raw_events']);seq=completed_features(history[:n]);metadata=torch.tensor([visible_vector(e) for e in history[:n]])
 classes=[None,None,{Q(v):i for i,v in enumerate(old['durations'])},{Q(v):i for i,v in enumerate(old['waits'])},{Q(v):i for i,v in enumerate(old['deltas'])}]
 labels=torch.zeros(n,5,dtype=torch.long);mask=torch.zeros(n,5,dtype=torch.bool);unknown=[Counter() for _ in range(5)]
 for i,row in enumerate(rows):
  target=row['target'];timing=row['target_timing'];labels[i,0]=target['pitch']-history[i]['pitch']+127;labels[i,1]=int(target['role']=='grace_attack');mask[i,:2]=True
  values=[target['notated_total_tied_duration_quarters'],None if timing is None else timing['intervening_notated_silence_quarters'],None if timing is None else timing['next_attack_onset_delta_quarters']]
  for k,value in enumerate(values,2):
   if value is None:continue
   if Q(value) in classes[k]:labels[i,k]=classes[k][Q(value)];mask[i,k]=True
   else:unknown[k][str(Q(value))]+=1
 results=[];out=ROOT/'training/research-archives/observed-progress-v191'
 with torch.no_grad():
  for seed in old['seeds']:
   for arm in old['arms']:
    checkpoint=ROOT/f'training/research-archives/observed-progress-v191/{arm}-{seed}-2304.pt';model=ObservedProgressModel(len(old['durations']),len(old['waits']),len(old['deltas']),arm=='observed_count');model.load_state_dict(torch.load(checkpoint,weights_only=False)['model']);model.eval();z=model.queries(seq,list(range(n)),metadata)
    measures=[]
    for k,head in enumerate(z):
     m=mask[:,k];measures.append(dict(head=k,covered=int(m.sum()),total=n,unknown_categories=dict(unknown[k]),accuracy=None if not m.any() else float((head[m].argmax(-1)==labels[m,k]).float().mean()),cross_entropy=None if not m.any() else float(F.cross_entropy(head[m],labels[m,k]))))
    # Independent source-prefix queries must equal corresponding full-sequence queries.
    key=lambda e:(Q(e['onset_quarters']),Q(e['grace_offset_quarters']))
    from training.causal_tie_attacks import causal_tie_attacks
    trace=causal_tie_attacks(line['raw_events'])['trace']
    for i in (0,n//2,n-1):
     at=trace[rows[i]['source_current_index']];prefix=visible_history([e for e in line['raw_events'] if key(e)<=key(at)]);pseq=completed_features(prefix);pmeta=torch.tensor([visible_vector(e) for e in prefix]);native=model.queries(pseq,[len(prefix)-1],pmeta)
     for k in range(5):torch.testing.assert_close(native[k][0],z[k][i],rtol=1e-5,atol=1e-6)
    raw=dict(predicted_classes=torch.stack([head.argmax(-1) for head in z],-1).tolist(),labels=labels.tolist(),label_mask=mask.tolist(),logits=[head.tolist() for head in z]);dest=out/f'{arm}-{seed}-grieg-queries.json.gz';dest.write_bytes(gzip.compress(json.dumps(raw,separators=(',',':')).encode(),mtime=0))
    result=dict(seed=seed,arm=arm,work=line['work'],group=line['group'],source_queries=n,heads=measures,checkpoint_sha256=sha(checkpoint),raw_sha256=sha(dest),independent_prefix_queries=3);results.append(result);print(result,flush=True)
 report=dict(results=results,candidate_sha256=sha(path),protocol_sha256=sha(ROOT/'training/reports/cross-composer-v186-protocol.json'),optimizer_updates=0,vocabulary_modified=False,installed=False,scope='Prospective development of one accompanied vocal work/group; historical research TRAIN reuse, not untouched final test or standalone musicality/cross-style certification. Unsupported timing labels masked explicitly, never used to extend classes.')
 (ROOT/'training/reports/development-v191.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
