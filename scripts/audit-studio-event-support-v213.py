#!/usr/bin/env python3
"""Source-event support audit; no vocabulary restriction or model changes."""
import gzip,json,math,sys
from pathlib import Path
from collections import Counter
from fractions import Fraction as Q
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import load_candidates,sha
old,_,_=load_candidates(ROOT);pairs=Counter((t['pitch_interval'],str(Q(t['onset_delta_quarters']))) for l in old for t in l['targets']);triples=Counter((t['pitch_interval'],str(Q(t['duration_quarters'])),str(Q(t['onset_delta_quarters']))) for l in old for t in l['targets']);p=ROOT/'training/reports/studio-long-context-v212-protocol.json';protocol=json.loads(p.read_text());models=[]
for spec in protocol['models']:
 if spec['label']!='dense':continue
 trace=ROOT/f"training/research-archives/studio-long-context-v212/dense-{spec['seed']}.json.gz";r=json.loads(gzip.decompress(trace.read_bytes()));rows=[x for x in r['cases'] if x['requested_history']=='all'];missingpair=[];missingtriple=[];n=overlap=first=0
 for c in rows:
  for i,x in enumerate(c['raw']):
   z=x['classes'];v=spec['vocab'];pair=(z[0]-127,str(Q(v['deltas'][z[4]])));triple=(pair[0],str(Q(v['durations'][z[2]])),pair[1]);n+=1;overlap+=x['overlap_with_previous'];first+=x['overlap_with_previous'] and i==0
   if pair not in pairs:missingpair.append(dict(case=c['case'],step=i+1,event=list(pair)))
   if triple not in triples:missingtriple.append(dict(case=c['case'],step=i+1,event=list(triple)))
 models.append(dict(seed=spec['seed'],trace_sha256=sha(trace),events=n,unseen_pitch_onset_pairs=missingpair,unseen_pitch_duration_onset_triples=missingtriple,overlap_events=overlap,first_event_overlaps=first))
a=Counter();b=Counter()
for (x,y),n in pairs.items():a[x]+=n;b[y]+=n
N=sum(pairs.values());mi=sum(n/N*math.log(n*N/(a[x]*b[y])) for (x,y),n in pairs.items());out=dict(protocol_sha256=sha(p),train_positions=N,train_pair_types=len(pairs),train_triple_types=len(triples),position_weighted_pitch_onset_mutual_information_nats=mi,models=models,new_optimizer_updates=0,scope='All latest dense seeds/full-prefix trajectories, not favorable case selection. Event support is not conditional likelihood, aesthetic quality or proof that joint modeling cannot help. Common events can form poor phrases; unseen combinations can be valid. No source retrieval, output filtering or repairs. Historically reused TRAIN/development, not blind.');(ROOT/'training/reports/studio-event-support-v213-audit.json').write_text(json.dumps(out,indent=2)+'\n')
