#!/usr/bin/env python3
"""Direct sliced-query checks and matched eligibility summaries for diagnostics."""
import gzip,hashlib,importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.persistent_attack_memory import PersistentAttackModel
from training.history_sensitivity import reset_history_queries

def main():
 torch.set_num_threads(1);spec=importlib.util.spec_from_file_location('verify181',ROOT/'scripts/train-persistent-memory-v180.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);old,parent,rows,vocab,deltas,events,trace,timeline,b,seq=h.data();rp=ROOT/'training/reports/history-use-v181.json';report=json.loads(rp.read_text());assert parent.sha(ROOT/'training/reports/history-use-v181-protocol.json')==report['protocol_sha256'];archive=ROOT/'training/research-archives/history-use-v181/generated-comparisons.json.gz';payload=archive.read_bytes();assert hashlib.sha256(payload).hexdigest()==report['generated_archive_sha256'];raw=json.loads(gzip.decompress(payload));assert len(raw)==20;checks=0
 for seed in (17,29):
  model=PersistentAttackModel(len(vocab['durations']),len(vocab['waits']),len(deltas));model.load_state_dict(torch.load(ROOT/f'training/research-archives/persistent-memory-v180/persistent-{seed}-1280.pt',weights_only=False)['model']);model.eval()
  with torch.no_grad():
   for length in (1,2,4,8,16,32,64,128):
    result=next(x for x in report['results'] if x['seed']==seed);record=next(x for x in result['true_source_ablation'] if x['retained_events']==length);assert record['eligible']==851-length
    for i in (128,400,850):
     start=i+1-length;partial={k:v[start:i+1] for k,v in seq.items()};direct=model.queries(partial,[length-1]);batched=reset_history_queries(model,seq,[i],length)
     assert all(torch.allclose(a,c,atol=2e-6,rtol=2e-6) for a,c in zip(direct,batched));checks+=1
  for g in result['true_source_gradients']:
   values=[v for v in g['older_than'].values() if v is not None];assert all(0<=v<=1 for v in values);assert all(a>=c-1e-7 for a,c in zip(values,values[1:]))
 comparisons=[]
 for case in raw:
  for query in case['comparisons']:
   if query['history_attacks']>128:comparisons.append(dict(seed=case['seed'],candidate_index=case['candidate_index'],step=query['step'],comparisons=query['comparisons']))
 summaries={}
 for group,selected in [('all_long_histories',comparisons),('initial_step0',[x for x in comparisons if x['step']==0]),('own_history_step64_plus',[x for x in comparisons if x['step']>=64])]:
  values=[]
  for length in (1,2,4,8,16,32,64,128):
   records=[next(y for y in x['comparisons'] if y['retained_events']==length) for x in selected];values.append(dict(retained_events=length,eligible=len(records),pitch_argmax_changes=sum(x['pitch_argmax_changes'] for x in records),mean_pitch_total_variation=sum(x['mean_pitch_total_variation'] for x in records)/len(records) if records else None))
  summaries[group]=values
 out=dict(direct_sliced_query_checks=checks,generated_records=20,matched_generated_cohort_rule='ALLselected histories with>128observed attacks, chosen by length only, not output quality; step0andstep>=64also separated',generated_matched_summaries=summaries,optimizer_updates=0,scope='Secondary matched-eligibility summaries; artificial reset/gradient diagnostics are not a replacement generation policy or musicality proof. No generated-state source-gold targets.')
 parent.write(ROOT/'training/reports/history-use-v181-verification.json',out);print(json.dumps(out,indent=2))
if __name__=='__main__':main()
