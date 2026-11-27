"""Independent source-target and TRAIN-only vocabulary checks before model training."""
import collections,gzip,hashlib,json
from fractions import Fraction as Q
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'training/reports';A=ROOT/'training/research-archives/solo-expansion-v339'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=json.loads((R/'solo-expansion-v339-protocol.json').read_text());assert sha(ROOT/'scripts/prepare-solo-expansion-v339.py')==p['implementation_sha256'];assert sha(A/'positions.json.gz')==p['positions_sha256'];assert sha(A/'train-vocabulary.json')==p['vocabulary_sha256']
 source={}
 for spec in p['sources']:
  path=ROOT/spec['path'];assert sha(path)==spec['sha256']
  for line in json.loads(gzip.decompress(path.read_bytes())):
   if line['group'] in p['groups']:source[line['group'],line['line']]=line
 rows=json.loads(gzip.decompress((A/'positions.json.gz').read_bytes()));seen=set();past=0;counts=collections.Counter();cohorts={g:collections.Counter() for g in p['groups']}
 for r in rows:
  key=(r['group'],r['line'],r['target_index']);assert key not in seen;seen.add(key);line=source[key[:2]];target=key[2];assert 1<=target<len(line['notes']);assert r['license']==line['source_edition_license']
  assert len(r['input'])==min(16,target)
  for j,note in zip(range(max(0,target-16),target+1),r['input']+[r['target']]):
   original=line['notes'][j];assert (note['pitch'],note['velocity'])==(original['pitch'],original['velocity'])
   assert abs(float(Q(note['duration_quarters']))-original['duration_beats'])<1e-9
   if j:
    annotation=line['targets'][j-1];assert Q(note['duration_quarters'])==Q(annotation['duration_quarters']) and Q(note['wait_quarters'])==Q(annotation['silence_quarters'])
    assert annotation['pitch']==note['pitch'] and annotation['source_target_index']==j
   else:assert Q(note['wait_quarters'])==0
   if j<target:past+=1
  run=1
  for j in range(target-2,-1,-1):
   if line['notes'][j]['pitch']!=line['notes'][target-1]['pitch']:break
   run+=1
  kind=('repeat_continue' if line['notes'][target]['pitch']==line['notes'][target-1]['pitch'] else 'repeat_exit') if run>=3 else 'background';assert kind==r['kind'];counts[r['group']]+=1;cohorts[r['group']][kind]+=1
 expected={(group,lineid,j) for (group,lineid),line in source.items() for j in range(1,len(line['notes']))};assert seen==expected and len(rows)==19783 and dict(counts)==p['counts']
 old=json.loads((ROOT/'training/research-archives/macro-notes-v323/train-vocabulary.json').read_text());v=json.loads((A/'train-vocabulary.json').read_text());assert isinstance(v['source'],str)
 for name in ('duration_quarters','wait_quarters'):
  assert v[name][:len(old[name])]==old[name]
  assert {Q(x) for x in v[name]}=={Q(x) for x in old[name]}|{Q(r['target'][name]) for r in rows}
  assert len(v[name])==len({Q(x) for x in v[name]})
 assert not any('Arban' in r['group'] for r in rows)
 out=dict(complete=True,positions_independently_verified=len(rows),past_notes_verified=past,source_lines=len(source),source_groups=len(counts),cohorts={k:dict(v) for k,v in cohorts.items()},all_original_target_positions_covered_once=True,all_train_classes_source_verified=True,Arban_excluded=True,models_loaded=False,optimizer_updates=0,installed=False)
 (R/'solo-expansion-v339-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
