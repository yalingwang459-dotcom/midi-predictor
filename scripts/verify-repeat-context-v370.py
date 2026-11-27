"""Independent recount of generic repeated-prefix coverage; no optimizer activity."""
import collections,gzip,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'training/reports'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 r=json.loads((R/'repeat-context-v370-audit.json').read_text());assert r['implementation_sha256']==sha(ROOT/'scripts/audit-repeat-context-coverage-v370.py');source=ROOT/'training/research-archives/solo-expansion-v339/positions.json.gz';path=ROOT/'training/research-archives/real-future-v361/rows.json.gz';pp=ROOT/'training/research-archives/shared-pairs-v366/pairs.json.gz';assert [sha(p) for p in (source,path,pp)]==[r['source_sha256'],r['future_sha256'],r['pair_sha256']];positions=json.loads(gzip.decompress(source.read_bytes()));future=json.loads(gzip.decompress(path.read_bytes()));pairs=json.loads(gzip.decompress(pp.read_bytes()));sg=collections.defaultdict(collections.Counter);pg=collections.defaultdict(collections.Counter);hist=collections.Counter()
 for row in future:
  a=positions[row['source_position']];sg[a['group']]['all_positions']+=1;ps=[x['pitch'] for x in a['input']]
  if len(ps)>=2 and ps[-2]==ps[-1]:sg[a['group']]['repeat_continue' if row['future'][0]['pitch']==ps[-1] else 'repeat_exit']+=1
 for pair in pairs:
  pg[pair['group']]['all_queries']+=1;ps=[x['pitch'] for x in pair['prefix']];kind='not_repeat2'
  if len(ps)>=2 and ps[-2]==ps[-1]:kind='repeat_continue' if pair['positive'][0]['pitch']==ps[-1] else 'repeat_exit';pg[pair['group']][kind]+=1
  hist[f"L{pair['length']}/{kind}"]+=1
 assert {k:dict(v) for k,v in sg.items()}==r['source_group_repeat_prefix_counts'] and {k:dict(v) for k,v in pg.items()}==r['shared_group_repeat_prefix_counts'] and dict(hist)==r['shared_length_repeat_prefix_counts'];assert len(future)==r['source_positions_with_real24']==17877 and len(pairs)==r['shared_queries']==77 and len({p['source_position'] for p in pairs})==r['shared_unique_positions']==67
 out=dict(complete=True,optimizer_updates=0,all_source_positions_independently_recounted=17877,all_shared_queries_independently_recounted=77,source_repeat_exits=sum(x['repeat_exit'] for x in sg.values()),source_repeat_continuations=sum(x['repeat_continue'] for x in sg.values()),shared_repeat_exits=sum(x['repeat_exit'] for x in pg.values()),shared_repeat_continuations=sum(x['repeat_continue'] for x in pg.values()),shared_L2_repeat_exits=hist['L2/repeat_exit'],shared_L2_repeat_continuations=hist['L2/repeat_continue'],scope='Trajectory query-prefix coverage only; ordinary72+18+5 supervision also contains legitimate repetitions. Does not prove wholetraining has zero repeatcontinuations or that coverage is solefailurecause.',installed=False);(R/'repeat-context-v370-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
