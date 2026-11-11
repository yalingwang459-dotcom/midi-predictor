#!/usr/bin/env python3
"""Keep all fixed cases; focus witnesses without inventing generated targets."""
import gzip,hashlib,importlib.util,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.causal_trace_contexts import causal_contexts,suffix_key
from training.source_motion_categories import observed_motion

def mod(n,p):
 s=importlib.util.spec_from_file_location(n,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 manifest=json.loads((ROOT/'training/reports/residual-contexts-v126-archive.json').read_text());r=json.loads(gzip.decompress((ROOT/manifest['archive_path']).read_bytes()));p=json.loads((ROOT/'training/reports/residual-contexts-v126-protocol.json').read_text());training=json.loads((ROOT/'training/reports/repeat-replay-v125-training.json').read_text());fresh=mod('fresh_summary126','scripts/evaluate-future-attacks-v113.py');fr,roster,_,ft,fs=fresh.prepare();setup=mod('setup_summary126','scripts/train-complete-expansion-v121.py');rows,old,horn,_,new,views,*_=setup.setup();ids=old+horn+new;arm_summaries=[];witnesses=[]
 for arm,oldarm in zip(r['results'],training['results']):
  residual=[]
  for case in arm['cases']:
   run=case['same24']
   if run is None:continue
   markers=[]
   for step in sorted(set([1,run['start_step'],run['confirmed_step']])):
    d=case['steps'][step-1];markers.append(dict(step=step,**{k:d[k] for k in ['observed_motion','repeat_probability','best_nonrepeat_delta','best_nonrepeat_probability','mode_delta','full_input_support','suffix_support']}))
   residual.append(dict(roster_index=case['roster_index'],work=case['work'],same24=run,first_pitch_mismatch_within32=case['first_pitch_mismatch_within32'],first_rhythm_mismatch_within32=case['first_rhythm_mismatch_within32'],markers=markers))
   if arm['variant']=='repeat_tail':
    k=case['roster_index'];ri=roster[k]['record_index'];events=oldarm['curve'][-1]['cases96'][k]['events'];view=list(causal_contexts(fr[ri],ft[ri],fs[ri],events))[run['confirmed_step']-1][0];key=suffix_key(view,8,3);matched=[i for i in ids if suffix_key(views[i],8,3)==key];witnesses.append(dict(seed=arm['seed'],roster_index=k,step=run['confirmed_step'],projection='8event motion3, no clock/register, not equivalent model input',source_positions=[dict(record_index=i,work=rows[i]['canonical_work'],line=rows[i]['source_line'],source_previous_event_index=rows[i]['source_previous_event_index'],actual_next_delta=rows[i]['target']['pitch']-rows[i]['observed'][-1]['pitch'],in_old_targeted_pool=i in old and observed_motion(rows[i]['observed'])['equal_attacks']>=3) for i in matched]))
  arm_summaries.append(dict(seed=arm['seed'],variant=arm['variant'],same24_cases=len(residual),first_source_pitch_wrong_at_step1=sum(c['first_pitch_mismatch_within32']==1 for c in arm['cases']),residuals=residual))
 (ROOT/'training/reports/residual-contexts-v126-summary.json').write_text(json.dumps(dict(results=arm_summaries,confirmed_targeted8event_witnesses=witnesses,scope='Read-only reused regression. Matching partial feature components does not authorize copying source successors into a generated context; no new training labels. First source mismatch limited to guaranteed32actual source attacks; later source targets not invented.',optimizer_updates=0,installed=False),indent=2)+'\n')
 print([(a['seed'],a['variant'],a['same24_cases']) for a in arm_summaries])
 for w in witnesses:print('WITNESS',w['roster_index'],w['source_positions'])
if __name__=='__main__':main()
