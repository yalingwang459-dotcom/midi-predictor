"""Zero-update accounting of actual causal lengths, aliases and feedback query lengths."""
import collections,gzip,importlib.util,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('prep',ROOT/'scripts/prepare-feedback-v347.py');p=importlib.util.module_from_spec(sp);sp.loader.exec_module(p)

def main():
 records,vocab,tensors,old_count,*_=p.e.setup();protocol=dict(date='2026-11-27',optimizer_updates=0,implementation_sha256=p.sha(Path(__file__)),input_preparation_sha256=p.sha(p.R/'feedback-v347-preparation.json'),input_draws_sha256=p.sha(p.R/'solo-expansion-v340-draws.json'),scope='Descriptive post-v348 training audit, not acceptance gate. Count actual lengths and unique source positions to distinguish truncation aliases from deliberate full-position supervision. Intermediate GRU states still get BPTT gradients; scarce final-readout targets do not mean untrained parameters or prove a loop cause.',installed=False)
 p.e.c.t.b.t.role.freeze(p.R/'length-coverage-v349-protocol.json',protocol);groups={};unique=collections.defaultdict(lambda:collections.defaultdict(set))
 for i,r in enumerate(records):
  m=r['metadata'];length=int(tensors['lengths'][i]);assert length==len(r['input']['notes']) and 1<=length<=16;key=m['domain']+'/'+m['split'];g=groups.setdefault(key,dict(raw_views=collections.Counter(),requested=collections.Counter()));g['raw_views'][length]+=1;g['requested'][m['requested_length']]+=1;unique[key][length].add(m['source_row'])
 for key,g in groups.items():g['unique_source_positions_by_actual_length']={length:len(unique[key][length]) for length in range(1,17)}
 pre=json.loads((p.R/'feedback-v347-preparation.json').read_text());draws=json.loads((p.R/'solo-expansion-v340-draws.json').read_text());runs={}
 for seed in (17,29):
  b=pre['seeds'][str(seed)];path=p.A/b['extra_archive'];assert p.sha(path)==b['extra_sha256'];extra=json.loads(gzip.decompress(path.read_bytes()));main=[x['expanded'] for x in draws[str(seed)][:600]];counts={name:collections.Counter() for name in ('main_supervised_lengths','extra_supervised_lengths','feedback_generation_query_lengths')}
  for row in main:
   for i in row:assert records[i]['metadata']['split']=='train';counts['main_supervised_lengths'][int(tensors['lengths'][i])]+=1
  for row in extra:
   for i in row:
    length=int(tensors['lengths'][i]);assert length>3 and records[i]['metadata']['split']=='train';counts['extra_supervised_lengths'][length]+=1
    for q in range(length-3,length):counts['feedback_generation_query_lengths'][q]+=1
  runs[str(seed)]=counts
 p.write(p.R/'length-coverage-v349-audit.json',dict(complete=True,optimizer_updates=0,groups=groups,runs=runs,interpretation='A next-note interface can query any causal length1..16. Nominal requested lengths are1,2,3,4,8,16, with shorter effective lengths from source starts. Sparse lengths are a coverage hypothesis to test with matched authentic-history sampling, not proof of the sole cause or permission to invent targets.',installed=False,musicality_verified=False))
 print(json.dumps(groups,indent=2),flush=True)
if __name__=='__main__':main()
