"""Resolve source-fed diagnostic records to archived source targets, no inference."""
import gzip,json,hashlib,sys
from pathlib import Path
from collections import Counter,defaultdict
import ijson
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 datasets=[f'training/research-archives/{n}/{f}.jsonl.gz' for n,f in [('spacing-events-v90','review-records'),('division-sources-v96','review-records'),('horn-studies-v105','review-records'),('complete-lines-v119','train-candidate-records'),('barline-execution-v120','train-candidate-records'),('vocal-expansion-v120','train-candidate-records'),('vocal-expansion-v120-additional','train-candidate-records'),('complete-vocal-v127','train-candidate-records'),('fresh-heldout-v112','evaluation-records')]]
 specs=[dict(path='training/research-archives/learned-motion-v123/source-fed-audit.json.gz',prefix='results.item.details.item'),dict(path='training/research-archives/frozen-residuals-v134/traces.json.gz',prefix='results.item.source_details.item'),dict(path='training/research-archives/frozen-residuals-v134/traces.json.gz',prefix='results.item.reserved_source_details.item')]
 scripts=['scripts/audit-learned-motion-v123.py','scripts/audit-frozen-residuals-v134.py','scripts/train-complete-expansion-v121.py','scripts/train-prefix-memory-v131.py','scripts/train-vocal-expansion-v128.py','scripts/train-horn-expansion-v106.py','scripts/train-observed-register-v104.py','scripts/train-adjacent-intervals-v103.py','scripts/evaluate-future-attacks-v113.py']
 pp=ROOT/'training/reports/studio-diagnostic-sources-v229-protocol.json';p=dict(date='2026-11-21',datasets=[dict(path=f,sha256=sha(ROOT/f)) for f in datasets],diagnostics=[dict(**s,sha256=sha(ROOT/s['path'])) for s in specs],generator_scripts={f:sha(ROOT/f) for f in scripts},design='Read generator import/setup chain, then resolve each source-fed diagnostic work/line/source_target_event_index to actual archived JSONL rows. Verify target_delta and observed anchor equal source row. Source Details and Reserved Source Details remain separate; generated native steps have no true source future and are NOT relabeled. Stream diagnostic arrays, load only row identity/delta/anchor metadata. No generator main/setup execution, model loading or optimizer calls.',limits='Links historical diagnostics to existing source archives; not an exhaustive binary checkpoint ancestry proof. Duplicate source/model diagnostics are correlated. New Loeillet remains reserved, unqueried and not certified blind.')
 if pp.exists():assert json.loads(pp.read_text())==p
 else:pp.write_text(json.dumps(p,indent=2)+'\n')
 lookup=defaultdict(list);inventory=[];hashes={}
 for path in datasets:
  works=Counter();groups=set();count=0;h=hashlib.sha256()
  with gzip.open(ROOT/path,'rb') as f:
   for raw in f:
    h.update(raw)
    if not raw.strip():continue
    r=json.loads(raw);key=(r['canonical_work'],r['source_line'],r['source_target_event_index']);anchor=r['observed'][-1]['pitch'];target=r['target']['pitch'];assert type(anchor) is int and type(target) is int;lookup[key].append(dict(dataset=path,delta=target-anchor,anchor=anchor));works[r['canonical_work']]+=1;groups.add(r.get('split_group'));count+=1
  hashes[path]=h.hexdigest();inventory.append(dict(path=path,rows=count,uncompressed_sha256=h.hexdigest(),works=dict(works),groups=sorted(x for x in groups if x)))
 for report in ['learned-motion-v123-protocol.json','prefix-memory-v131-protocol.json']:
  r=json.loads((ROOT/'training/reports'/report).read_text())
  for path,expected in r['source_hashes'].items():assert hashes[path]==expected
 old=json.loads((ROOT/'training/reports/continued-learning-v99-training.json').read_text())['protocol'];assert hashes[datasets[0]]==old['data_sha256'] and hashes[datasets[1]]==old['new_record_sha256'];horn=json.loads((ROOT/'training/reports/horn-studies-v105-audit.json').read_text());assert hashes[datasets[2]]==horn['uncompressed_sha256']
 results=[]
 for spec in specs:
  counts=Counter();works=Counter();sources=Counter();unresolved=[]
  with gzip.open(ROOT/spec['path'],'rb') as f:
   for d in ijson.items(f,spec['prefix']):
    counts['records']+=1;key=(d['work'],d['line'],d['source_target_event_index']);candidates=lookup.get(key,[]);valid=[x for x in candidates if x['delta']==d['target_delta'] and x['anchor']==d['motion']['anchor']]
    if not valid:
     counts['unresolved']+=1
     if len(unresolved)<12:unresolved.append(dict(key=key,target_delta=d['target_delta'],anchor=d['motion']['anchor'],source_candidates=candidates))
    else:
     counts['resolved']+=1;works[d['work']]+=1
     for path in {x['dataset'] for x in valid}:sources[path]+=1
  results.append(dict(**spec,counts=dict(counts),works=dict(works),linked_sources=dict(sources),unresolved_examples=unresolved));print(spec['prefix'],dict(counts),flush=True)
 out=dict(complete=True,protocol_sha256=sha(pp),source_inventory=inventory,results=results,all_source_fed_records_linked=all(not r['counts'].get('unresolved') for r in results),new_candidate_work_present_in_linked_names=any('loeillet' in work.lower() for r in results for work in r['works']),generated_contexts_relabelled=0,models_loaded=False,optimizer_updates=0,training_admitted=False,fresh_blind_certified=False,limitations=p['limits']);(ROOT/'training/reports/studio-diagnostic-sources-v229.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
