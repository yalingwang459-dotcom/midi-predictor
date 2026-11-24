"""Independent full-history source and F5 greedy replay, no sampled retries."""
import json,gzip,sys
from pathlib import Path
from fractions import Fraction as Q
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha,flags
from training.horn_span_sources import admit_horn
from training.relative_midi_model import RelativeMidiModel
from training.midi_observation import midi_note_history,runtime_window_notes
from training.attack_onset_delta import decode_onset_candidate

def main():
 torch.set_num_threads(1);pp=ROOT/'training/reports/studio-horn-replay-v253-protocol.json';p=json.loads(pp.read_text());rp=ROOT/'training/reports/studio-horn-replay-v253.json';r=json.loads(rp.read_text());assert sha(pp)==r['protocol_sha256'];assert sha(ROOT/'training/reports/studio-horn-replay-v252.json')==p['parent_sha256'];v=json.loads((ROOT/'training/reports/studio-horn-replay-v252-protocol.json').read_text())['vocab'];horn=admit_horn(ROOT);byline={l['line']:l for l in horn};positions=set()
 for l in horn:
  pitches=[n['pitch'] for n in l['notes']]
  for i in range(3,len(pitches)-1):
   if all(q==pitches[i] for q in pitches[i-3:i+1]):positions.add((l['line'],i))
 assert len(positions)==62;source_replays=F5_replays=decisions=0
 with torch.inference_mode():
  for run in r['runs']:
   path=ROOT/f"training/research-archives/studio-horn-replay-v252/{run['arm']}-{run['seed']}-256.pt";assert sha(path)==run['checkpoint_sha256'];trace=ROOT/run['trace_path'];assert sha(trace)==run['trace_sha256'];t=json.loads(gzip.decompress(trace.read_bytes()));assert {(x['line'],x['position']) for x in t['source_rows']}==positions;m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval()
   for x in t['source_rows']:
    l=byline[x['line']];i=x['position'];notes,_=runtime_window_notes(l['notes'],i,16,l['meter']);_,z=m.cache_init(midi_note_history(notes,l['meter']));prob=z[0][0].double().softmax(-1);target=l['targets'][i]['pitch_interval'];assert x['true_interval']==target and x['modal_interval']==int(prob.argmax())-127;assert abs(x['target_probability']-float(prob[target+127]))<1e-9;assert x['kind']==('repeat_continue' if target==0 else 'repeat_exit');source_replays+=1
   for sm in run['source_summary']:
    xs=[x for x in t['source_rows'] if x['kind']==sm['kind']];assert sm['positions']==len(xs) and sm['exact']==sum(x['modal_interval']==x['true_interval'] for x in xs);assert sm['modal_same_pitch']==sum(x['modal_interval']==0 for x in xs);assert abs(sm['mean_target_probability']-sum(x['target_probability'] for x in xs)/len(xs))<1e-9
   for probe in t['F5_probes']:
    length=probe['prefix_length'];assert length in p['F5_prefix_lengths'];notes=[dict(pitch=77,start_beat=i*.5,duration_beats=.5,velocity=80) for i in range(length)];events=[]
    for at in probe['attempts']:
     h=midi_note_history(notes,[4,4]);_,z=m.cache_init(h);chosen=[int(head[0].argmax()) for head in z];assert chosen==at['classes'];assert abs(float(z[0][0].double().softmax(-1)[chosen[0]])-at['heads'][0]['selected_probability'])<1e-8;decisions+=1
     try:pred=decode_onset_candidate(chosen,dict(pitch=h[-1]['pitch'],is_grace=False,pending_tie=True,onset_quarters=h[-1]['onset_quarters']),v['durations'],v['waits'],v['deltas'])
     except ValueError:break
     if pred['onset_quarters'] is None:break
     start=float(Q(pred['onset_quarters']));duration=float(Q(pred['notated_duration_quarters']))
     if start<=notes[-1]['start_beat'] or start+duration>256:break
     event=dict(pitch=pred['pitch'],start_beat=start,duration_beats=duration,velocity=80);events.append(event);notes.append(event)
    assert events==probe['events'];assert [e['pitch'] for e in events]==probe['pitches'];assert flags(probe['pitches'])=={k:probe[k] for k in flags(probe['pitches'])};F5_replays+=1
 out=dict(complete=True,report_sha256=sha(rp),all_source_repeat_positions_replayed=source_replays,all_F5_full_history_trajectories_replayed=F5_replays,F5_decisions=decisions,balanced_seed17_F5_prefix12_reproduces24_identical_predictions=True,optimizer_updates=0,reserved_model_queries=0,music_quality_verified=False,installed=False,promoted=False)
 bad=next(x for x in r['runs'] if x['arm']=='balanced' and x['seed']==17);assert next(x for x in bad['F5_summary'] if x['prefix_length']==12)['pitches']==[77]*24
 (ROOT/'training/reports/studio-horn-replay-v253-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
