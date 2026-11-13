#!/usr/bin/env python3
"""Actual matched training lengths versus unchanged first-hold states."""
import gzip,hashlib,importlib.util,json,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.fixed_size_batches import full_batches
from training.genuine_context_suffix import half_short_requests

def main():
 spec=importlib.util.spec_from_file_location('length_data156',ROOT/'scripts/train-prefix-memory-v131.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);rows,old,horn,_,complete,_,_,_,_,_,_,_,_,hashes,purcell=m.setup();lengths=[len(r['observed']) for r in rows];added=[]
 path=ROOT/'training/research-archives/source-contexts-v153/candidates.json.gz'
 for item in json.loads(gzip.decompress(path.read_bytes())):
  for r in item['candidate']['contexts']:
   if r['target'] is not None:added.append(len(lengths));lengths.append(len(r['input']['observed']))
 pool=json.loads((ROOT/'training/reports/prefix-memory-v131-training.json').read_text())['protocol']['pool_indices'];training=json.loads((ROOT/'training/reports/source-context-expansion-v154-training.json').read_text());results=[]
 for seed in [17,29]:
  streams=[list(full_batches(ids,seed+o,256,n)) for ids,o,n in [(old,0,32),(horn,100000,32),(complete,200000,16),(pool,300000,16),(purcell,400000,16)]];extra=list(full_batches(added,seed+500000,256,16));short=list(full_batches([1,2,4,8,16,32],seed+800000,256,64));requests=Counter();actual=Counter();digest=hashlib.sha256()
  for step in range(256):
   a,b,c,d,e=[s[step][1] for s in streams];ids=a+b+c+extra[step][1]+d+e;q=half_short_requests(short[step][1]);digest.update(json.dumps(dict(ids=ids,requests=q),separators=(',',':')).encode()+b'\n');requests.update(q);actual.update(min(lengths[i],n) for i,n in zip(ids,q))
  ref=next(a for a in training['results'] if a['seed']==seed and a['arm']=='source_voice_expansion');assert digest.hexdigest()==ref['checkpoints'][-1]['schedule_sha256'];results.append(dict(seed=seed,requested_lengths=dict(sorted(requests.items())),actual_lengths=dict(sorted(actual.items())),actual_non_sparse_lengths=sum(v for k,v in actual.items() if k not in [1,2,4,8,16,32,64])))
 audit=json.loads((ROOT/'training/reports/cold-components-v155.json').read_text());traces=json.loads(gzip.decompress((ROOT/audit['archive']).read_bytes()));holds=[]
 for r in traces:
  for c in r['cases']:
   at=c['onsets']['first_same24_window_start']
   if at is not None:
    length=c['trace'][at+1]['context_events'];holds.append(dict(seed=r['seed'],start_pitch=c['start_pitch'],first_hold_output_index=at+1,context_events=length,not_explicitly_requested=length not in [1,2,4,8,16,32,64]))
 out=dict(date='2026-11-13',training_source_hashes=hashes,training_lengths=results,cold_first_holds=holds,holds_at_non_explicit_lengths=sum(h['not_explicitly_requested'] for h in holds),optimizer_updates=0,scope='Actual lengths include naturally shorter source prefixes. Rare coverage is not zero coverage and does not prove a causal explanation; no generated context receives a source target.',installed=False)
 (ROOT/'training/reports/context-lengths-v156.json').write_text(json.dumps(out,indent=2)+'\n');print([(r['seed'],r['actual_non_sparse_lengths'],sum(r['actual_lengths'].values())) for r in results]);print('first holds at non-explicit lengths',out['holds_at_non_explicit_lengths'],'/',len(holds))
if __name__=='__main__':main()
