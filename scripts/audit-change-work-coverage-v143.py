#!/usr/bin/env python3
"""Count actual source transition coverage by canonical work, without admission."""
import hashlib,importlib.util,json,sys
from collections import defaultdict,Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
s=importlib.util.spec_from_file_location('conditions143',ROOT/'scripts/audit-conditional-changes-v143.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def main():
 rows,old,horn,val,new,views,_,_,_,_,_,nd,nw,hashes,vocals=m.mod('coverage143','scripts/train-prefix-memory-v131.py').setup();fr,_,_,_,_=m.mod('fresh_coverage143','scripts/evaluate-future-attacks-v113.py').prepare();results={}
 for name,data,ids in [('train',rows,old+horn+new+vocals),('old_validation',rows,val),('reused_source',fr,list(range(len(fr))))]:
  counts=defaultdict(Counter)
  for i in ids:
   for cat in m.categories(data[i]):counts[cat][data[i]['canonical_work']]+=1
  results[name]={cat:dict(n=sum(c.values()),work_count=len(c),per_work=dict(sorted(c.items(),key=lambda p:(-p[1],p[0])))) for cat,c in counts.items()}
 out=dict(source_hashes=hashes,scope='Canonical work coverage of actual source transitions, not independent phrase count, harmonic analysis, new corpus admission or musicality targets. Original TRAIN/validation boundaries unchanged.',results=results,optimizer_updates=0,installed=False)
 p=ROOT/'training/reports/conditional-change-work-coverage-v143.json';assert not p.exists();p.write_text(json.dumps(out,indent=2)+'\n')
 for cohort,r in results.items():
  for cat in ['positive_wait','duration_changed','direction_reverse']:print(cohort,cat,r[cat]['n'],r[cat]['work_count'],list(r[cat]['per_work'].items())[:5])
if __name__=='__main__':main()
