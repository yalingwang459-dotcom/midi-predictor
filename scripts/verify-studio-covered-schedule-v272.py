"""Fixed source coverage, context ablation and causal request checks."""
import json,gzip,sys,copy
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.covered_repeat_sources import coverage_positions,replace_scheduled
from training.midi_observation import runtime_window_notes,midi_note_history
from training.research_note_backend import prepare_history
from training.quartet_span_trial import work_index,locate
from training.studio_task_learning import LENGTHS
lines=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-expanded-v268/candidate-segments.json.gz').read_bytes()));before=copy.deepcopy(lines);pos=coverage_positions(lines);assert len(pos)==len(set(pos))==29
for li,i in pos:
 ps=[n['pitch'] for n in lines[li]['notes']];assert len(set(ps[i-3:i+1]))==1;assert lines[li]['targets'][i]['pitch_interval']==ps[i+1]-ps[i]
seen=set()
for step in range(15):
 base=[(1,0,0,LENGTHS[j%7]) for j in range(12)];a=replace_scheduled(base,step,pos,False);b=replace_scheduled(base,step,pos,True);assert a[:10]==b[:10]==base[:10]
 for j in (10,11):
  assert a[j][:3]==b[j][:3];assert a[j][3]==base[j][3];assert b[j][3]==16;_,li,i,length=b[j];seen.add((li,i));line=lines[li];ns,origin=runtime_window_notes(line['notes'],i,length,line['meter']);assert len(ns)>=4 and len({n['pitch'] for n in ns[-4:]})==1
  payload=dict(project=dict(version=1,tempo=80,numerator=line['meter'][0],denominator=line['meter'][1],tracks=[dict(id='lead',role='melody',instrument='piano',notes=ns)]),selected_track_id='lead');assert prepare_history(payload)[3]==midi_note_history(ns,line['meter'])
  future=line['notes'][:i+1]+[dict(pitch=1,start_beat=999999,duration_beats=99,velocity=1)];assert runtime_window_notes(future,i,length,line['meter'])==(ns,origin)
assert seen==set(pos);assert lines==before
out=dict(complete=True,all_29_actual_contexts_covered_within_15_updates=True,identical_targets_and_first10_uniform_slots=True,only_last2_scheduled_context_lengths_differ=True,causal_runtime_parity_checks=30,no_source_notes_or_targets_modified=True,optimizer_updates=0)
(ROOT/'training/reports/studio-covered-schedule-v272-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
