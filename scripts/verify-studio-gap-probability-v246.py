"""Independent CDF selection/full-rebuild replay and all uniform-draw audit."""
import json,gzip,math,sys
from pathlib import Path
from fractions import Fraction as Q
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha,flags
from training.relative_midi_model import RelativeMidiModel
from training.midi_observation import midi_note_history
from training.attack_onset_delta import decode_onset_candidate

def manual(z,u):
 values=[float(x) for x in z];maximum=max(values);weights=[math.exp(x-maximum) for x in values];total=sum(weights);c=0.
 for i,w in enumerate(weights):
  c+=w/total
  if u<c:return i
 return len(values)-1

def main():
 torch.set_num_threads(1);pp=ROOT/'training/reports/studio-gap-probability-v246-protocol.json';p=json.loads(pp.read_text());rp=ROOT/'training/reports/studio-gap-probability-v246.json';r=json.loads(rp.read_text());assert sha(pp)==r['protocol_sha256'];assert sha(ROOT/'training/reports/studio-gap-only-v245.json')==p['base_report_sha256'];v=p['vocab'];replays=0;uniforms=0;attempts=0;summary=[]
 for run in r['runs']:
  assert sha(ROOT/run['path'])==run['sha256'];assert sha(ROOT/run['trace_path'])==run['trace_sha256'];rows=json.loads(gzip.decompress((ROOT/run['trace_path']).read_bytes()));assert len(rows)==run['trajectories']==204;m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(torch.load(ROOT/run['path'],weights_only=False)['model']);m.eval()
  with torch.inference_mode():
   for row in rows:
    assert row['cache_argmax_mismatches']==row['sampling_cache_mismatches']==0;assert row['pitches']==[e['pitch'] for e in row['events']];previous=dict(pitch=p['cases'][row['case_index']]['pitches'][-1],start_beat=(len(p['cases'][row['case_index']]['pitches'])-1)*.5,duration_beats=.5)
    for event,raw,at in zip(row['events'],row['raw'],row['attempts']):
     assert raw['classes']==at['classes'] and raw['classes'][1]==0;assert event['pitch']==previous['pitch']+raw['classes'][0]-127;assert 0<=event['pitch']<=127 and event['duration_beats']>0;assert abs((event['start_beat']-previous['start_beat'])-(previous['duration_beats']+float(Q(v['waits'][raw['classes'][3]]))))<1e-7;assert event['duration_beats']==float(Q(v['durations'][raw['classes'][2]]));gap=event['start_beat']-previous['start_beat']-previous['duration_beats'];assert raw['overlap_with_previous']==(gap < -1e-8);previous=event
    assert {k:row[k] for k in flags(row['pitches'])}==flags(row['pitches']);assert len(row['attempts'])==len(row['events'])+(not row['complete24']);attempts+=len(row['attempts']);ci=row['case_index'];ds=row['draw_seed'];case=p['cases'][ci];g=torch.Generator().manual_seed(241000000+ds*100+ci) if ds is not None else None
    for step,at in enumerate(row['attempts']):
     assert at['step']==step
     if ds is None:assert at['uniforms'] is None
     else:assert torch.rand(5,dtype=torch.float64,generator=g).tolist()==at['uniforms'];uniforms+=5
    if ci not in (0,6,11) or ds not in (None,11):continue
    notes=[dict(pitch=x,start_beat=i*.5,duration_beats=.5,velocity=80) for i,x in enumerate(case['pitches'])];events=[]
    for at in row['attempts']:
     h=midi_note_history(notes,[4,4]);_,z=m.cache_init(h);chosen=[]
     for k,head in enumerate(z):
      sample=row['mode']=='all_sample' or row['mode']=='pitch_sample' and k==0;selected=manual(head[0],at['uniforms'][k]) if sample else max(range(len(head[0])),key=lambda i:float(head[0][i]));chosen.append(selected);probs=head[0].double().softmax(-1);assert abs(float(probs[selected])-at['heads'][k]['selected_probability'])<1e-5
     assert chosen==at['classes']
     if chosen[1]!=0:break
     pitch=notes[-1]['pitch']+chosen[0]-127
     if not 0<=pitch<=127:break
     start=notes[-1]['start_beat']+notes[-1]['duration_beats']+float(Q(v['waits'][chosen[3]]));duration=float(Q(v['durations'][chosen[2]]))
     if start<=notes[-1]['start_beat'] or start+duration>256:break
     pred={'pitch':pitch}
     event=dict(pitch=pred['pitch'],start_beat=start,duration_beats=duration,velocity=notes[-1]['velocity']);events.append(event);notes.append(event)
    assert events==row['events'];replays+=1
  for mode in p['modes']:
   items=[x for x in rows if x['mode']==mode];sm=next(x for x in r['summary'] if x['seed']==run['seed'] and x['arm']==run['arm'] and x['mode']==mode);assert sm['cases']==len(items) and sm['complete24']==sum(x['complete24'] for x in items);assert sm['flags']=={k:sum(x[k] for x in items) for k in sm['flags']};assert sm['large_leap_cases']==sum(any(abs(a['classes'][0]-127)>12 for a in x['raw']) for x in items);summary.append(sm)
 aggregate=[]
 for model_arm in ['expanded','gap_only']:
  for mode in p['modes']:
   group=[s for s in summary if s['arm']==model_arm and s['mode']==mode];aggregate.append(dict(arm=model_arm,mode=mode,trajectories=sum(s['cases'] for s in group),complete24=sum(s['complete24'] for s in group),direction12=sum(s['flags']['same_direction12'] for s in group),same8=sum(s['flags']['same8'] for s in group),AB8=sum(s['flags']['alternating8'] for s in group),overlap_cases=sum(s['overlap_cases'] for s in group),large_leap_cases=sum(s['large_leap_cases'] for s in group)))
 assert r['trajectories']==816 and r['optimizer_updates']==0
 out=dict(complete=True,report_sha256=sha(rp),all_precommitted_uniforms_replayed=uniforms,all_attempts_verified=attempts,independent_python_CDF_full_history_rebuild_trajectories=replays,all_trace_hashes_and_flags_verified=True,aggregate=aggregate,optimizer_updates=0,reserved_model_queries=0,music_quality_verified=False,promoted=False,installed=False,scope='Overlap zero by explicit monophonic gap contract, not learned. Dormant fifth-head selection is replayed only to preserve common uniforms, never used for onset. Legacy protocol timing reduction threshold is inapplicable to this structural comparison; actual four models listed in models field are authoritative.')
 (ROOT/'training/reports/studio-gap-probability-v246-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
