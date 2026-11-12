#!/usr/bin/env python3
"""Executed membership and independent native-label-schema verification."""
import hashlib,importlib.util,json,sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.register_written_attack import batch

def main():
 spec=importlib.util.spec_from_file_location('verify_membership147',ROOT/'scripts/train-prefix-memory-v131.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);rows,old,horn,val,new,views,_,_,_,_,_,nd,nw,hashes,vocals=m.setup();ids=old+horn+new+vocals;p=ROOT/'training/reports/phrase-evidence-v147.json';r=json.loads(p.read_text());assert hashes==r['source_hashes'] and len(ids)==r['n_train_positions']==22101
 works=Counter(rows[i]['canonical_work'] for i in ids);groups=Counter(rows[i]['split_group'] for i in ids);assert len(works)==r['canonical_works']==46 and len(groups)==r['split_groups']==11 and dict(groups)==r['per_group'];assert {w:v['source_positions'] for w,v in r['per_work'].items()}==dict(works)
 assert len(horn)==11416 and len({rows[i]['canonical_work'] for i in horn})==34 and len({rows[i]['split_group'] for i in horn})==1
 dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)};checked=0
 for start in range(0,len(ids),128):
  chunk=ids[start:start+128];x,n,y,anchor=batch(rows,chunk,views,dv,wv);assert x.shape[-1]==9 and y.shape[1]==4
  for index,label,a in zip(chunk,y.tolist(),anchor.tolist()):
   row=rows[index];assert set(row['target'])=={'role','pitch','written_duration_quarters'};assert a==row['observed'][-1]['pitch'];wait=str(sum((Fraction(t['written_duration_quarters']) for t in row['target_intervening_timing']),Fraction(0)));expected=[row['target']['pitch']-a+127,int(row['target']['role']=='grace'),dv[row['target']['written_duration_quarters']],wv[wait]];assert label==expected;checked+=1
 assert r['actual_target_schema']['explicit_phrase_or_cadence_target_positions']==0 and r['actual_target_schema']['current_training_rows_with_target_fields_other_than_role_pitch_duration']==0
 for file,expected in dict(r['report_hashes'],**r['prior_evidence_hashes']).items():assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest()==expected
 out=dict(all_checks_passed=True,report_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),native_source_target_vectors_checked=checked,canonical_works=46,split_groups=11,horn_works_in_one_collection=34,explicit_current_phrase_cadence_targets=0,scope='All current TRAINlabels independently reconstructed from raw source fields and compared with batch tensors. This verifies current schema/membership, not that implicit phrase learning is impossible or that more data/auxiliary labels alone solve music quality.',models_queried=0,optimizer_updates=0,installed=False)
 (ROOT/'training/reports/phrase-evidence-v147-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
