"""Source-context and all-summary reconstruction independent of model execution."""
import json,gzip,hashlib
from pathlib import Path
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
rp=ROOT/'training/reports/studio-vocal-context-v270.json';r=json.loads(rp.read_text());pp=ROOT/'training/reports/studio-vocal-context-v270-protocol.json';p=json.loads(pp.read_text());tp=ROOT/'training/research-archives/studio-vocal-context-v270/traces.json.gz';assert sha(pp)==r['protocol_sha256'];assert sha(tp)==r['trace_sha256'];traces=json.loads(gzip.decompress(tp.read_bytes()));cp=ROOT/'training/research-archives/studio-expanded-v268/candidate-segments.json.gz';assert sha(cp)==p['source_sha256'];lines=json.loads(gzip.decompress(cp.read_bytes()));contexts=p['contexts'];seen=set();groups=defaultdict(list)
for c in contexts:
 line=lines[c['line']];ps=[n['pitch'] for n in line['notes']];i=c['position'];assert (c['line'],i) not in seen;seen.add((c['line'],i));assert len(set(ps[i-3:i+1]))==1;assert c['target']==ps[i+1]-ps[i];assert c['kind']==('repeat_continue' if ps[i+1]==ps[i] else 'repeat_exit');assert c['history_length']==min(i+1,16);groups[(c['group'],c['history_length'],c['tail4_input_sha256'])].append(c)
pairs=[];aliases=[]
for cs in groups.values():
 for a in cs:
  for b in cs:
   if a['kind']=='repeat_exit' and b['kind']=='repeat_continue':
    (aliases if a['full_input_sha256']==b['full_input_sha256'] else pairs).append([a['index'],b['index']])
assert pairs==p['pairs'] and aliases==p['full_input_aliases'];queries=0
for trace,summary in zip(traces,r['runs']):
 for length_report in summary['by_history_length']:
  ds=trace['decisions'][str(length_report['length'])];assert len(ds)==29
  for d,c in zip(ds,contexts):assert d['context']==c['index'] and d['target']==c['target'] and d['kind']==c['kind'] and 0<=d['repeat_probability']<=1
  assert length_report['exit_exact']==sum(d['kind']=='repeat_exit' and d['target']==d['predicted_interval'] for d in ds);assert length_report['exit_wrongly_same']==sum(d['kind']=='repeat_exit' and d['predicted_interval']==0 for d in ds);assert length_report['continue_exact']==sum(d['kind']=='repeat_continue' and d['predicted_interval']==0 for d in ds);queries+=len(ds)
assert queries==r['queries']==580;assert r['maximum_native_probability_error']<2e-5
out=dict(complete=True,queries_verified=queries,natural_pairs_reconstructed=len(pairs),effective_history_lengths={str(n):dict(Counter(min(c['position']+1,n) for c in contexts)) for n in p['lengths']},contexts_with_more_observed_notes_at32_than16=sum(c['position']+1>16 for c in contexts),maximum_native_probability_error=r['maximum_native_probability_error'],optimizer_updates=0,music_quality_verified=False)
(ROOT/'training/reports/studio-vocal-context-v270-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
