"""Independent length accounting directly from compressed source records, no tensor cache."""
import collections,gzip,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'training/reports'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
base=json.loads(gzip.decompress((ROOT/'training/research-archives/macro-notes-v323/rows.json.gz').read_bytes()));solo=json.loads(gzip.decompress((ROOT/'training/research-archives/solo-expansion-v339/positions.json.gz').read_bytes()));L=(1,2,3,4,8,16)
meta=[(r['metadata']['domain'],r['metadata']['split'],r['metadata']['requested_length'],len(r['input']['notes']),r['metadata']['source_row']) for r in base]
meta.extend(('solo','train',length,min(length,len(r['input'])),i) for i,r in enumerate(solo) for length in L)
report=json.loads((R/'length-coverage-v349-audit.json').read_text());protocol=json.loads((R/'length-coverage-v349-protocol.json').read_text());assert protocol['implementation_sha256']==sha(ROOT/'scripts/audit-length-coverage-v349.py');assert protocol['input_preparation_sha256']==sha(R/'feedback-v347-preparation.json');assert protocol['input_draws_sha256']==sha(R/'solo-expansion-v340-draws.json');groups={};positions=collections.defaultdict(lambda:collections.defaultdict(set))
for domain,split,requested,length,row in meta:
 key=domain+'/'+split;g=groups.setdefault(key,dict(raw_views=collections.Counter(),requested=collections.Counter()));g['raw_views'][length]+=1;g['requested'][requested]+=1;positions[key][length].add(row)
for key,g in groups.items():g['unique_source_positions_by_actual_length']={i:len(positions[key][i]) for i in range(1,17)}
assert json.loads(json.dumps(groups))==report['groups'];draws=json.loads((R/'solo-expansion-v340-draws.json').read_text());pre=json.loads((R/'feedback-v347-preparation.json').read_text());runs={}
for seed in (17,29):
 b=pre['seeds'][str(seed)];path=ROOT/'training/research-archives/feedback-v347'/b['extra_archive'];assert sha(path)==b['extra_sha256'];extra=json.loads(gzip.decompress(path.read_bytes()));c={k:collections.Counter() for k in ('main_supervised_lengths','extra_supervised_lengths','feedback_generation_query_lengths')}
 for item in draws[str(seed)][:600]:
  for i in item['expanded']:d,split,l,length,row=meta[i];assert split=='train';c['main_supervised_lengths'][length]+=1
 for batch in extra:
  for i in batch:
   d,split,l,length,row=meta[i];assert split=='train' and length>3;c['extra_supervised_lengths'][length]+=1
   c['feedback_generation_query_lengths'].update([length-3,length-2,length-1])
 runs[str(seed)]=c
assert json.loads(json.dumps(runs))==report['runs'];(R/'length-coverage-v349-verification.json').write_text(json.dumps(dict(complete=True,optimizer_updates=0,all_record_lengths_rebuilt_without_tensor_cache=len(meta),all_unique_position_and_draw_counts_verified=True,installed=False),indent=2)+'\n')
print('VERIFIED',len(meta))
