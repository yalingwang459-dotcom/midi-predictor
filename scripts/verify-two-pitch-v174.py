#!/usr/bin/env python3
"""Reconstruct true-source conditional cohorts independently from archived decisions."""
import gzip,hashlib,importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.attack_timeline import TimelineAttackModel

def main():
 torch.set_num_threads(1);spec=importlib.util.spec_from_file_location('source174verify',ROOT/'scripts/train-timeline-comparison-v173.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);rows,vocab,deltas,events,trace,timeline,old,batches=h.data();report=json.loads((ROOT/'training/reports/two-pitch-v174.json').read_text());p=ROOT/'training/research-archives/two-pitch-v174/true-source-decisions.json.gz';payload=p.read_bytes();assert hashlib.sha256(payload).hexdigest()==report['raw_sha256'];raw=json.loads(gzip.decompress(payload));conditions=0;replays=0
 for item in raw:
  arm,seed=item['arm'],item['seed'];r=next(x for x in report['results'] if x['arm']==arm and x['seed']==seed);records=item['source_records'];assert len(records)==851
  for i,x in enumerate(records):assert x['index']==i and x['current']==timeline[i]['pitch'] and x['true_next']==rows[i]['target']['pitch']
  cases=[i for i in range(2,851) if timeline[i]['pitch']==timeline[i-2]['pitch'] and timeline[i]['pitch']!=timeline[i-1]['pitch']];exits=[i for i in cases if rows[i]['target']['pitch']!=timeline[i-1]['pitch']];assert len(cases)==192 and len(exits)==121;assert sum(records[i]['predicted_next']==timeline[i-1]['pitch'] for i in exits)==r['exits_wrongly_returning_B'];assert sum(records[i]['predicted_next']==records[i]['true_next'] for i in exits)==r['exits_exact_pitch'];conditions+=851
  path=ROOT/f'training/research-archives/timeline-comparison-v173/{arm}-{seed}-256.pt';assert h.sha(path)==r['checkpoint_sha256'];model=TimelineAttackModel(len(vocab['durations']),len(vocab['waits']),len(deltas));model.load_state_dict(torch.load(path,weights_only=False)['model']);model.eval();ids=[0,1,8,32,64,128,256,400,600,800]+exits[:10]
  with torch.no_grad():pred=model(h.subset(batches[arm],ids))[0].argmax(-1).tolist()
  for i,y in zip(ids,pred):assert y-127+timeline[i]['pitch']==records[i]['predicted_next'];replays+=1
 output=dict(true_source_records_verified=conditions,actual_saved_weight_queries_replayed=replays,conditional_cohorts_recomputed=4,optimizer_updates=0,generated_gold_labels_created=0);h.write(ROOT/'training/reports/two-pitch-v174-verification.json',output);print(json.dumps(output,indent=2))
if __name__=='__main__':main()
