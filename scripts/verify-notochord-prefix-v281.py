"""Synthetic contract tests only, without loading or executing upstream model code."""
import sys,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.notochord_event_prefix import encode_event_prefix,decode_complete_events

def n(p=60,s=0,d=1,v=80):return dict(pitch=p,start_beat=s,duration_beats=d,velocity=v)
def bad(fn):
 try:fn()
 except (ValueError,KeyError):return
 raise AssertionError('Expected explicit rejection')
checks=[]
a=encode_event_prefix([n(),n(62,1,.5)],1,120);assert a['events']==[dict(inst=1,pitch=60,vel=80,time=0.),dict(inst=1,pitch=60,vel=0,time=.5),dict(inst=1,pitch=62,vel=80,time=0.),dict(inst=1,pitch=62,vel=0,time=.25)];checks.append('beats_to_seconds_and_zero_based_GM')
a=encode_event_prefix([n(),n(60,1,1)],1,60,127);assert [x['vel'] for x in a['events']]==[80,0,80,0] and all(x['inst']==128 for x in a['events']);checks.append('same_pitch_touching_NoteOff_before_NoteOn')
a=encode_event_prefix([n(64,2,.5),n(65,4,1)],1,120);assert [e['time'] for e in a['events']]==[1.,.25,.75,.5] and a['query_clock_seconds']==2.5;checks.append('initial_silence_and_internal_rest_preserved')
base=[n(),n(62,1,1)];assert encode_event_prefix(base+[n(999,-1,-1)],1,84)==encode_event_prefix(base,1,84);checks.append('future_mutation_does_not_enter_prefix')
for tempo in (60,84,120):
 notes=[n(60,0,.5),n(62,.5,1),n(62,2,2)];events=encode_event_prefix(notes,2,tempo)['events'];back=decode_complete_events(events,tempo)
 for a,b in zip(notes,back):
  assert a['pitch']==b['pitch'] and a['velocity']==b['velocity'];assert abs(a['start_beat']-b['start_beat'])<1e-10 and abs(a['duration_beats']-b['duration_beats'])<1e-10
checks.append('roundtrip_three_tempos')
bad(lambda:encode_event_prefix([n(60,0,2),n(64,1,1)],1,120));checks.append('overlap_rejected_without_highest_note_selection')
bad(lambda:encode_event_prefix([n(),n(64)],1,120));checks.append('simultaneous_chord_rejected')
for value in (0,-1,float('nan'),float('inf'),True):bad(lambda value=value:encode_event_prefix([n()],0,value))
checks.append('invalid_tempos_rejected')
for program in (-1,128,True):bad(lambda program=program:encode_event_prefix([n()],0,120,program))
checks.append('invalid_programs_rejected')
for note in (n(v=0),n(p=128),n(d=0),n(s=-1),n(v=True)):bad(lambda note=note:encode_event_prefix([note],0,120))
checks.append('invalid_written_notes_rejected')
events=encode_event_prefix([n()],0,120)['events'];bad(lambda:decode_complete_events(events[:1],120));checks.append('missing_noteoff_never_fabricates_duration')
bad(lambda:decode_complete_events([dict(inst=1,pitch=62,vel=0,time=.5)],120));checks.append('unmatched_noteoff_rejected')
out=dict(complete=True,contract_tests_passed=len(checks),checks=checks,upstream_model_executed=False,weights_downloaded=False,model_predictions_tested=False,latency_certified=False,music_quality_verified=False,installed=False)
(ROOT/'training/reports/notochord-prefix-v281-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
