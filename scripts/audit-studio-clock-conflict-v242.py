"""Reconstruct current-duration/onset/gap consistency from saved decoder traces."""
import json,gzip,math,sys
from pathlib import Path
from fractions import Fraction as Q
from collections import defaultdict,Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha,load_candidates
from training.solo_flute_trial import admit_solo
from training.midi_observation import midi_note_history
from training.visible_current_note import visible_vector

def main():
 prior=ROOT/'training/reports/studio-probability-selection-v241.json';r=json.loads(prior.read_text());p=json.loads((ROOT/'training/reports/studio-probability-selection-v241-protocol.json').read_text());v=p['vocab'];pp=ROOT/'training/reports/studio-clock-conflict-v242-protocol.json';protocol=dict(date='2026-11-21',prior_sha256=sha(prior),trace_hashes={x['trace_path']:x['trace_sha256'] for x in r['runs']},design='No new model calls. Reconstruct each accepted event using its ACTUALprevious/user-visible rectangle duration, sampled/greedy onset-delta class and silence class. Compare delta=current_duration+wait, distinguish NEXTdurationhead from current duration, count overlap and first-error origin. Independently check actual TRAINsource timing labels for same identity. Diagnostic implied gap-based delta never used to modify output. No optimizer, clipping or repaired continuation.',limits='Finite saved research traces, not actual installed GUI failure proof. Monophonic source timing identity does not make all musical overlap invalid. Cause of neural-head errors not determined.')
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 outrows=[];witnesses=[];total=0
 for run in r['runs']:
  assert sha(ROOT/run['trace_path'])==run['trace_sha256'];rows=json.loads(gzip.decompress((ROOT/run['trace_path']).read_bytes()))
  for mode in p['modes']:
   counts=Counter();cases=[x for x in rows if x['mode']==mode]
   for row in cases:
    prefix=p['cases'][row['case_index']]['pitches'];previous=dict(pitch=prefix[-1],start_beat=(len(prefix)-1)*.5,duration_beats=.5);first=True
    for step,(note,raw) in enumerate(zip(row['events'],row['raw'])):
     duration=Q(str(previous['duration_beats']));delta=Q(v['deltas'][raw['classes'][4]]);wait=Q(v['waits'][raw['classes'][3]]);assert wait>=0;expected_gap=delta-duration;gap=note['start_beat']-previous['start_beat']-previous['duration_beats'];assert abs(float(expected_gap)-gap)<1e-7;assert raw['overlap_with_previous']==(gap < -1e-8);identity_error=abs(float(delta-duration-wait))>1e-7;overlap=gap < -1e-8;counts['events']+=1;counts['head_identity_conflicts']+=identity_error;counts['overlap_events']+=overlap;counts['zero_wait_yet_overlap']+=overlap and wait==0
     h=midi_note_history([previous],[4,4]);assert abs(visible_vector(h[-1])[0]-math.log1p(float(duration)))<1e-12;counts['visible_duration_identity_checks']+=1
     if overlap:
      assert identity_error and delta<float(duration)+1e-7
      counts['overlap_after_AI_duration' if step else 'overlap_after_user_prefix']+=1
      if first:
       counts['first_overlap_cases']+=1;first=False
       if len([w for w in witnesses if w['seed']==run['seed'] and w['arm']==run['arm'] and w['mode']==mode])<3:witnesses.append(dict(seed=run['seed'],arm=run['arm'],mode=mode,case=row['case'],draw_seed=row['draw_seed'],step=step,current_duration=str(duration),next_duration=str(Q(v['durations'][raw['classes'][2]])),onset_delta=str(delta),silence_head=str(wait),actual_gap=gap,diagnostic_current_duration_plus_wait=str(duration+wait),origin='previous_AI_note' if step else 'user_prefix'))
     previous=note;total+=1
   outrows.append(dict(seed=run['seed'],arm=run['arm'],mode=mode,cases=len(cases),counts=dict(counts)))
 old,dev,_=load_candidates(ROOT);solo=admit_solo(ROOT);source=[]
 for label,lines in [('old_TRAIN',old),('solo_TRAIN',solo)]:
  checked=0;bad=[]
  for line in lines:
   for i,t in enumerate(line['targets']):
    current=Q(str(line['notes'][i]['duration_beats']));delta=Q(t['onset_delta_quarters']);wait=Q(t['silence_quarters']);checked+=1
    if abs(float(delta-current-wait))>1e-7:bad.append(dict(line=line['line'],index=i))
  source.append(dict(pool=label,positions=checked,identity_violations=bad));assert not bad
 report=dict(complete=True,protocol_sha256=sha(pp),accepted_events_checked=total,rows=outrows,witnesses=witnesses,source_checks=source,model_queries=0,optimizer_updates=0,outputs_modified=0,music_quality_verified=False,promoted=False,installed=False);(ROOT/'training/reports/studio-clock-conflict-v242.json').write_text(json.dumps(report,indent=2)+'\n');print('COMPLETE',total,'accepted events,source identities',source,flush=True)
if __name__=='__main__':main()
