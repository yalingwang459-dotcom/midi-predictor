"""Read-only generic repeat-prefix coverage, no regression pitch or test prompt in mining."""
import collections,gzip,hashlib,json
from fractions import Fraction as Q
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'training/reports'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def classify(past,target):
 run=1
 for x in reversed(past[:-1]):
  if x['pitch']!=past[-1]['pitch']:break
  run+=1
 return dict(suffix_run=run,repeat2=run>=2,next_continues=target['pitch']==past[-1]['pitch'],equal_last_durations=len(past)>=2 and Q(past[-1]['duration_quarters'])==Q(past[-2]['duration_quarters']))
def main():
 prep=json.loads((R/'real-future-v361-preparation.json').read_text());source=ROOT/'training/research-archives/solo-expansion-v339/positions.json.gz';assert sha(source)==prep['source_sha256'];positions=json.loads(gzip.decompress(source.read_bytes()));path=ROOT/'training/research-archives/real-future-v361'/prep['rows_archive'];assert sha(path)==prep['rows_sha256'];future=json.loads(gzip.decompress(path.read_bytes()));pp=ROOT/'training/research-archives/shared-pairs-v366/pairs.json.gz';protocol=json.loads((R/'trajectory-preference-v367-protocol.json').read_text());assert sha(pp)==protocol['pair_sha256'];pairs=json.loads(gzip.decompress(pp.read_bytes()));hist=collections.Counter();group=collections.defaultdict(collections.Counter);source_ids=set();source_counts=collections.defaultdict(collections.Counter)
 for r in future:
  p=positions[r['source_position']];f=classify(p['input'],r['future'][0]);source_counts[p['group']]['all_positions']+=1
  if f['repeat2']:source_counts[p['group']]['repeat_continue' if f['next_continues'] else 'repeat_exit']+=1
 for r in pairs:
  raw=positions[r['source_position']];assert r['prefix']==[dict(pitch=x['pitch']+r['shift'],velocity=x['velocity'],duration_quarters=str(Q(x['duration_quarters'])*Q(r['scale'])),wait_quarters=str(Q(x['wait_quarters'])*Q(r['scale']))) for x in raw['input'][-r['length']:]];f=classify(r['prefix'],r['positive'][0]);group[r['group']]['all_queries']+=1;source_ids.add(r['source_position'])
  key=f"L{r['length']}/"+('repeat_continue' if f['next_continues'] else 'repeat_exit') if f['repeat2'] else f"L{r['length']}/not_repeat2";hist[key]+=1
  if f['repeat2']:group[r['group']]['repeat_continue' if f['next_continues'] else 'repeat_exit']+=1
 report=dict(complete=True,optimizer_updates=0,implementation_sha256=sha(Path(__file__)),source_sha256=sha(source),future_sha256=sha(path),pair_sha256=sha(pp),source_positions_with_real24=len(future),shared_queries=len(pairs),shared_unique_positions=len(source_ids),source_group_repeat_prefix_counts={k:dict(v) for k,v in sorted(source_counts.items())},shared_group_repeat_prefix_counts={k:dict(v) for k,v in sorted(group.items())},shared_length_repeat_prefix_counts=dict(sorted(hist.items())),scope='Descriptive source-context coverage, generic samepitch suffix>=2 and actualnextpitch. No testpitch/primer selection or labels, no new training. Counts are views versus sourcepositions explicitly distinguished. Sparse coverage alone does not prove causality; common short repeatedprefixes may admit several musical nextnotes.',installed=False)
 (R/'repeat-context-v370-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
