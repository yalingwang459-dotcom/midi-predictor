"""Independent tuple-based input grouping, avoiding the producer's byte-hash grouping."""
import collections,gzip,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.direct_anchor_v374 import initial_views,KEYS
R=ROOT/'training/reports'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 r=json.loads((R/'anchor-identifiability-v374.json').read_text());assert sha(ROOT/'training/direct_anchor_v374.py')==r['helper_sha256'] and sha(ROOT/'scripts/audit-anchor-identifiability-v374.py')==r['implementation_sha256'];path=ROOT/'training/research-archives/repeat-trajectories-v371/rows.json.gz';assert sha(path)==r['source_sha256'];views,f=initial_views(json.loads(gzip.decompress(path.read_bytes())));groups=collections.defaultdict(list)
 for j in range(len(views)):groups[tuple(tuple(f[k][j].reshape(-1).tolist()) for k in KEYS)].append(j)
 good=set();out={}
 for ids in groups.values():
  if len({int(f['target'][j]) for j in ids})==1:good.update(ids)
 for length in (2,4,8,16):
  g=[ids for ids in groups.values() if views[ids[0]]['length']==length];out[str(length)]=dict(n=sum(map(len,g)),distinct_inputs=len(g),conflicting_inputs=sum(len({int(f['target'][j]) for j in ids})>1 for ids in g),exact_label_ceiling=sum(max(collections.Counter(int(f['target'][j]) for j in ids).values()) for ids in g),unambiguous_views=sum(j in good for ids in g for j in ids))
 assert out==r['by_length'];assert sum(j in good and v['length']==16 and v['kind']=='repeat_exit' for j,v in enumerate(views))==r['unambiguous_L16_exit']==271;assert sum(j in good and v['length']==16 and v['kind']=='repeat_continue' for j,v in enumerate(views))==r['unambiguous_L16_continue']==66;report=dict(complete=True,optimizer_updates=0,all_actual_input_label_groups_independently_rebuilt=True,views=len(views),unambiguous_L16_exit=271,unambiguous_L16_continue=66,scope='TRAINidentifiabilitynotmusicacceptance;ambiguousviewsretainedintraining, notdeployedlookup.',installed=False);(R/'anchor-identifiability-v374-verification.json').write_text(json.dumps(report,indent=2)+'\n');print('VERIFIED_ORACLE',len(views))
if __name__=='__main__':main()
