#!/usr/bin/env python3
"""Whole TRAIN-union repeat-context candidate pool, never generated labels."""
import gzip,hashlib,importlib.util,json,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.source_motion_categories import observed_motion

def main():
 s=importlib.util.spec_from_file_location('pool126base',ROOT/'scripts/train-complete-expansion-v121.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);rows,old,horn,_,new,_,_,_,_,_,_,_,_,hashes=m.setup();cohorts={i:name for name,pool in [('old',old),('horn',horn),('complete',new)] for i in pool};selected=[];counts={name:Counter() for name in ['old','horn','complete']};long=Counter()
 for i in old+horn+new:
  state=observed_motion(rows[i]['observed'])
  if state['equal_attacks']<3:continue
  name=cohorts[i];label='repeat' if rows[i]['target']['pitch']==state['anchor'] else 'exit';counts[name][label]+=1
  if state['equal_attacks']>=8:long[label]+=1
  selected.append(dict(record_index=i,cohort=name,row=rows[i]))
 assert len(selected)==249 and sum(c['repeat'] for c in counts.values())==135 and sum(c['exit'] for c in counts.values())==114;raw=('\n'.join(json.dumps(item,separators=(',',':')) for item in selected)+'\n').encode();archive=ROOT/'training/research-archives/residual-contexts-v126/whole-train-repeat-candidates.jsonl.gz';archive.parent.mkdir(parents=True,exist_ok=True);archive.write_bytes(gzip.compress(raw,mtime=0));out=dict(status='SOURCE_REPLAY_CANDIDATES_NOT_A_NEW_TRAINING_RUN',selection='All currently TRAIN-union source positions with at least3equal observed attacks, fixed threshold inherited from v123/v124; no generated suffix, heldout target, composer preference or class quota used in selection.',positions=len(selected),cohort_counts={k:dict(v) for k,v in counts.items()},observed_at_least8= dict(long),source_hashes=hashes,archive_path=str(archive.relative_to(ROOT)),uncompressed_sha256=hashlib.sha256(raw).hexdigest(),scope='249existing verified source positions, not249new works or new source notes. Old141+horn102+complete6; all legitimate repeats retained. Does not fill missing long-tail exit examples or address first-source-decision regressions. No replay weighting/budget/experiment outcome chosen here.',optimizer_updates=0,installed=False)
 (ROOT/'training/reports/repeat-candidates-v126.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
