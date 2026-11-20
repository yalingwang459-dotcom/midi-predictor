#!/usr/bin/env python3
"""Trace free continuation from real development prefixes; no training or repairs."""
import json,sys
from fractions import Fraction as Q
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import load_candidates,flags,sha
from training.contour_midi_model import ContourMidiModel
from training.midi_observation import midi_note_history,runtime_window_notes
from training.attack_onset_delta import decode_onset_candidate

def main():
 torch.set_num_threads(1);_,dev,_=load_candidates(ROOT);r=json.loads((ROOT/'training/reports/studio-contour-v204.json').read_text());v=json.loads((ROOT/'training/reports/studio-contour-v204-protocol.json').read_text())['vocab'];models=[]
 for run in r['runs']:
  path=ROOT/f"training/research-archives/studio-contour-v204/{run['arm']}-{run['seed']}-512.pt";assert sha(path)==run['checkpoint_sha256'];m=ContourMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),run['arm']=='contour');m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval();cases=[]
  with torch.no_grad():
   for start in range(3,len(dev['targets'])-24,8):
    notes,_=runtime_window_notes(dev['notes'],start,4,dev['meter']);offset=dev['notes'][start]['start_beat']-notes[-1]['start_beat'];trace=[];pitches=[];stop=None;first_disagreement=None;first_direction=None
    for step in range(24):
     h=midi_note_history(notes,dev['meter']);_,z=m.cache_init(h);classes=[int(x[0].argmax()) for x in z];e=h[-1]
     try:pred=decode_onset_candidate(classes,dict(pitch=e['pitch'],is_grace=False,pending_tie=True,onset_quarters=e['onset_quarters']),v['durations'],v['waits'],v['deltas'])
     except ValueError as error:stop=str(error);break
     if pred['onset_quarters'] is None:stop='unsupported grace timing';break
     onset=float(Q(pred['onset_quarters']));duration=float(Q(pred['notated_duration_quarters']))
     if onset<=notes[-1]['start_beat'] or onset+duration>256:stop='outside project range';break
     reference=dev['notes'][start+step+1];pitch=pred['pitch'];pitches.append(pitch)
     if first_disagreement is None and pitch!=reference['pitch']:first_disagreement=step+1
     if first_direction is None and flags(pitches)['same_direction12']:first_direction=step+1
     trace.append(dict(step=step+1,observed_last_four_pitches=[n['pitch'] for n in notes[-4:]],predicted_pitch=pitch,predicted_start=onset,predicted_duration=duration,recorded_source_pitch=reference['pitch'],recorded_source_start=reference['start_beat']-offset,recorded_source_duration=reference['duration_beats']))
     notes.append(dict(pitch=pitch,start_beat=onset,duration_beats=duration,velocity=notes[-1]['velocity']))
    cases.append(dict(prefix_source_end=start,complete24=len(pitches)==24,first_source_pitch_disagreement_step=first_disagreement,first_direction12_end_step=first_direction,stop=stop,pitches=pitches,trace=trace,**flags(pitches)))
  models.append(dict(arm=run['arm'],seed=run['seed'],checkpoint_sha256=sha(path),cases=cases))
 out=dict(new_optimizer_updates=0,scope='Actual four-note development prefixes and raw five-head free timing/pitch generation. Grieg historically reused, not blind. Reference notes align by ordinal after the source prefix; after branching, they are not unique correct targets or necessarily time-aligned events. First disagreement is descriptive, not the first aesthetically wrong note. This post-training diagnostic does not modify acceptance criteria.',models=models);(ROOT/'training/reports/studio-contour-v204-real-prefix-traces.json').write_text(json.dumps(out,indent=2)+'\n');print('Real-prefix traces saved')
if __name__=='__main__':main()
