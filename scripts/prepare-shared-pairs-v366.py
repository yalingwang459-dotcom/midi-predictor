"""Shared multi-parent hard-negative dataset, preserving all original coverage thresholds."""
import collections,gzip,importlib.util,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('mine',ROOT/'scripts/mine-augmented-pairs-v365.py');p=importlib.util.module_from_spec(sp);sp.loader.exec_module(p)
R=p.R;A=ROOT/'training/research-archives/shared-pairs-v366'
def query_key(r):return (r['source_position'],r['length'],r['shift'],r['scale'])
def prepare(items):
 byquery=collections.defaultdict(list)
 for seed,r in items:byquery[query_key(r)].append(dict(**r,negative_origin_seed=seed))
 chosen=[]
 for key,rows in byquery.items():
  rows.sort(key=lambda x:(not x['negative_pattern']['same16'],-x['negative_pattern']['longest_same'],p.n.sha(p.A/f"pairs-{x['negative_origin_seed']}.json.gz"),x['id']));chosen.append(rows[0])
 chosen.sort(key=lambda x:(not x['negative_pattern']['same16'],__import__('hashlib').sha256(str(query_key(x)).encode()).hexdigest()));out=[];perposition=collections.Counter();counts=collections.Counter()
 for r in chosen:
  if perposition[r['source_position']]>=2 or counts[r['group']]>=16:continue
  out.append(r);perposition[r['source_position']]+=1;counts[r['group']]+=1
 return out

def main():
 A.mkdir(exist_ok=True);source=json.loads((R/'augmented-pairs-v365-preparation.json').read_text());protocol=dict(date='2026-11-27',optimizer_updates=0,implementation_sha256=p.n.sha(Path(__file__)),input_preparation_sha256=p.n.sha(R/'augmented-pairs-v365-preparation.json'),scope='New shared-dataset design, not a claim v365per-seed coverage passed. Pool both frozenparents observednegatives, deduplicate sourceposition/length/shift/scale, prioritize realmodel same16 thenlongestrun/hash, cap2peroriginalposition and16pergroup. No inventednegative or changedpositive. Both future training seeds use exactly this SAME pool; ownreference likelihoods can differ. Same8unique/group +4unisonpairs/2groups criteria retained. Different parents need not each generate every bad example.',min_unique_pairs_per_group=8,min_same16_pairs=4,min_same16_groups=2,frozen_before_combined_coverage_query=True,installed=False);p.n.e.c.t.b.t.role.freeze(R/'shared-pairs-v366-protocol.json',protocol);items=[]
 for seed in (17,29):
  info=source['results'][str(seed)];path=p.A/info['archive'];assert p.n.sha(path)==info['sha256'];items.extend((seed,r) for r in json.loads(gzip.decompress(path.read_bytes())))
 out=prepare(items);counts=collections.Counter(r['group'] for r in out);groups=set(source['results']['17']['counts']);counts={g:counts[g] for g in sorted(groups)};same=[r for r in out if r['negative_pattern']['same16']];samegroups=sorted({r['group'] for r in same});passed=all(x>=8 for x in counts.values()) and len(same)>=4 and len(samegroups)>=2;path=A/'pairs.json.gz';path.write_bytes(gzip.compress(json.dumps(out,separators=(',',':')).encode(),mtime=0));p.n.write(R/'shared-pairs-v366-preparation.json',dict(complete=True,optimizer_updates=0,protocol_sha256=p.n.sha(R/'shared-pairs-v366-protocol.json'),archive=path.name,sha256=p.n.sha(path),pairs=len(out),counts=counts,same16_pairs=len(same),same16_groups=samegroups,passes_coverage=passed,original_per_seed_mining_pass=source['all_coverage_pass'],installed=False));print('SHARED_COVERAGE',passed,'counts',counts,'same16',len(same),samegroups,flush=True)
if __name__=='__main__':main()
