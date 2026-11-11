#!/usr/bin/env python3
"""Exact model-visible TRAIN input conflicts; source metadata never used as input."""
import gzip,hashlib,importlib.util,json,struct,sys
from collections import Counter,defaultdict
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.observed_input_aliases import input_bytes
from training.source_motion_categories import observed_motion

def main():
 spec=importlib.util.spec_from_file_location('alias123base',ROOT/'scripts/audit-learned-motion-v123.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base);rows,old,horn,_,new,views,*_=base.setup();ids=old+horn+new;groups=defaultdict(list);keys={}
 for i in ids:
  anchor=rows[i]['observed'][-1]['pitch'];key=input_bytes(views[i])+struct.pack('<i',anchor)
  independent=struct.pack('<I',len(views[i]))+torch.tensor(views[i],dtype=torch.float32).numpy().tobytes()+struct.pack('<i',anchor);assert key==independent;keys[i]=key;groups[key].append(i)
 labels={key:Counter(rows[i]['target']['pitch']-rows[i]['observed'][-1]['pitch'] for i in values) for key,values in groups.items()};ambiguous={key for key,c in labels.items() if 0 in c and len(c)>1};conflicts=[dict(input_sha256=hashlib.sha256(key).hexdigest(),record_indices=values,pitch_delta_counts=dict(labels[key])) for key,values in groups.items() if len(labels[key])>1];summary=json.loads((ROOT/'training/reports/learned-motion-v123-audit.json').read_text());r=json.loads(gzip.decompress((ROOT/summary['details_archive']).read_bytes()));out=[]
 for arm in r['results']:
  details={d['record_index']:d for d in arm['details']};cohorts={}
  for name,pool in [('old',old),('horn',horn),('complete',new)]:
   cohorts[name]={}
   for threshold in [2,3,4,8,16]:
    exits=[i for i in pool if details[i]['motion']['equal_attacks']>=threshold and details[i]['target_delta']!=0];mixed=[i for i in exits if keys[i] in ambiguous];clear=[i for i in exits if keys[i] not in ambiguous];cohorts[name][str(threshold)]=dict(actual_exit_positions=len(exits),exit_positions_with_identical_input_also_labeled_repeat=len(mixed),unambiguous_exit_positions=len(clear),unambiguous_exits_predicted_repeat=sum(details[i]['mode_delta']==0 for i in clear),mixed_exits_predicted_repeat=sum(details[i]['mode_delta']==0 for i in mixed))
  out.append(dict(seed=arm['seed'],variant=arm['variant'],cohorts=cohorts));print(arm['seed'],arm['variant'],cohorts['old']['3'],flush=True)
 report=dict(scope='TRAIN union only; exact float32 nine-feature sequence+length+integer physical anchor. Work/line identifiers excluded because model does not receive them. Both deterministic input serializations agree on all21933 positions. Aliases constrain exact source reproduction, not all valid music. Ambiguity means both repeat and exit targets for identical input; mixed exit pitch labels alone do not justify predicting repeat.',positions=len(ids),distinct_inputs=len(groups),conflicting_pitch_groups=len(conflicts),positions_in_pitch_conflicts=sum(len(x['record_indices']) for x in conflicts),repeat_exit_ambiguous_groups=len(ambiguous),maximum_exact_source_agreement_correct=sum(max(c.values()) for c in labels.values()),pitch_conflict_witnesses=conflicts,results=out,optimizer_updates=0,models_loaded=False,installed=False)
 (ROOT/'training/reports/motion-input-aliases-v123.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
