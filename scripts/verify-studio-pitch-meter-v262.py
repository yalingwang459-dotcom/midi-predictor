"""Independent full-history source and F5 greedy replay, no sampled retries."""
import json,gzip,sys
from pathlib import Path
from fractions import Fraction as Q
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha,flags
from training.horn_span_sources import admit_horn
from training.pitch_meter_split import PitchMeterSplitModel
from training.gap_only_clock import decode_gap_candidate
from training.midi_observation import midi_note_history,runtime_window_notes
from training.attack_onset_delta import decode_onset_candidate

def main():
 torch.set_num_threads(1);pp=ROOT/'training/reports/studio-pitch-meter-v262-protocol.json';p=json.loads(pp.read_text());rp=ROOT/'training/reports/studio-pitch-meter-v262.json';r=json.loads(rp.read_text());assert sha(pp)==r['protocol_sha256'];assert sha(ROOT/'training/reports/studio-pitch-meter-v261.json')==p['parent_sha256'];v=json.loads((ROOT/'training/reports/studio-pitch-meter-v261-protocol.json').read_text())['vocab'];horn=admit_horn(ROOT);byline={l['line']:l for l in horn};positions=set()
 for l in horn:
  pitches=[n['pitch'] for n in l['notes']]
  for i in range(3,len(pitches)-1):
   if all(q==pitches[i] for q in pitches[i-3:i+1]):positions.add((l['line'],i))
 assert len(positions)==62;source_replays=F5_replays=decisions=0;max_cache_probability_error=0.;structural_meter_invariance_queries=0
 with torch.inference_mode():
  for run in r['runs']:
   path=ROOT/f"training/research-archives/studio-pitch-meter-v261/{run['arm']}-{run['seed']}-256.pt";assert sha(path)==run['checkpoint_sha256'];trace=ROOT/run['trace_path'];assert sha(trace)==run['trace_sha256'];t=json.loads(gzip.decompress(trace.read_bytes()));assert {(x['line'],x['position']) for x in t['source_rows']}==positions;m=PitchMeterSplitModel(len(v['durations']),len(v['waits']),len(v['deltas']),run['arm']=='pitch_blind');m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval()
   for x in t['source_rows']:
    l=byline[x['line']];i=x['position'];notes,_=runtime_window_notes(l['notes'],i,16,l['meter']);_,z=m.cache_init(midi_note_history(notes,l['meter']));prob=z[0][0].double().softmax(-1);target=l['targets'][i]['pitch_interval'];assert x['true_interval']==target and x['modal_interval']==int(prob.argmax())-127;assert abs(x['target_probability']-float(prob[target+127]))<1e-9;assert abs(x['probability_same']-float(prob[127]))<1e-9;assert x['kind']==('repeat_continue' if target==0 else 'repeat_exit');source_replays+=1
   for sm in run['source_summary']:
    xs=[x for x in t['source_rows'] if x['kind']==sm['kind']];assert sm['positions']==len(xs) and sm['exact']==sum(x['modal_interval']==x['true_interval'] for x in xs);assert sm['modal_same_pitch']==sum(x['modal_interval']==0 for x in xs);assert abs(sm['mean_target_probability']-sum(x['target_probability'] for x in xs)/len(xs))<1e-9
   pairp=ROOT/'training/reports/studio-prefix-pairs-v257-protocol.json';assert sha(pairp)==p['prefix_pair_protocol_sha256'];ps=json.loads(pairp.read_text());lookup={(x['line'],x['position']):x for x in t['source_rows']};contrasts=[]
   for pair in ps['pairs']:
    e=ps['contexts'][pair['exit_context']];c=ps['contexts'][pair['continue_context']];contrasts.append(lookup[(c['line'],c['source_position'])]['probability_same']-lookup[(e['line'],e['source_position'])]['probability_same'])
   sm=run['pair_summary'];assert sm['pairs']==len(contrasts) and sm['positive_repeat_probability_contrasts']==sum(x>1e-6 for x in contrasts);assert sm['negative_repeat_probability_contrasts']==sum(x < -1e-6 for x in contrasts);assert abs(sm['mean_repeat_probability_contrast']-sum(contrasts)/len(contrasts))<1e-9
   for probe in t['F5_probes']:
    length=probe['prefix_length'];assert length in p['F5_prefix_lengths'];notes=[dict(pitch=77,start_beat=i*.5,duration_beats=.5,velocity=80) for i in range(length)];events=[]
    for at in probe['attempts']:
     h=midi_note_history(notes,[4,4]);_,z=m.cache_init(h)
     if run['arm']=='pitch_blind':
      _,other_meter=m.cache_init(midi_note_history(notes,[6,8]));assert torch.equal(z[0],other_meter[0]);structural_meter_invariance_queries+=1
     chosen=[int(head[0].argmax()) for head in z];assert chosen==at['classes'];error=abs(float(z[0][0].double().softmax(-1)[chosen[0]])-at['heads'][0]['selected_probability']);max_cache_probability_error=max(max_cache_probability_error,error);assert error<2e-5;decisions+=1
     try:pred=decode_gap_candidate(chosen,h[-1],v) if probe['timing_contract']=='gap' else decode_onset_candidate(chosen,dict(pitch=h[-1]['pitch'],is_grace=False,pending_tie=True,onset_quarters=h[-1]['onset_quarters']),v['durations'],v['waits'],v['deltas'])
     except ValueError:break
     if pred['onset_quarters'] is None:break
     start=float(Q(pred['onset_quarters']));duration=float(Q(pred['notated_duration_quarters']))
     if start<=notes[-1]['start_beat'] or start+duration>256:break
     event=dict(pitch=pred['pitch'],start_beat=start,duration_beats=duration,velocity=80);events.append(event);notes.append(event)
    assert events==probe['events'];assert [e['pitch'] for e in events]==probe['pitches'];assert flags(probe['pitches'])=={k:probe[k] for k in flags(probe['pitches'])};F5_replays+=1
 comparisons=[]
 for seed in (17,29):
  control=next(x for x in r['runs'] if x['seed']==seed and x['arm']=='full_meter');candidate=next(x for x in r['runs'] if x['seed']==seed and x['arm']=='pitch_blind')
  a={x['kind']:x for x in control['source_summary']};b={x['kind']:x for x in candidate['source_summary']};oldf={x['prefix_length']:x for x in control['F5_summary'] if x['timing_contract']=='delta'};newf={x['prefix_length']:x for x in candidate['F5_summary'] if x['timing_contract']=='delta'};comparisons.append(dict(seed=seed,exit_exact_retained=b['repeat_exit']['exact']>=a['repeat_exit']['exact'],continue_exact_retained=b['repeat_continue']['exact']>=a['repeat_continue']['exact'],wrong_same_on_source_exit_reduced=b['repeat_exit']['modal_same_pitch']<a['repeat_exit']['modal_same_pitch'],no_new_F5_same8=all(not newf[k]['same8'] or oldf[k]['same8'] for k in oldf)))
 out=dict(complete=True,report_sha256=sha(rp),all_source_repeat_positions_replayed=source_replays,all_F5_full_history_trajectories_replayed=F5_replays,F5_decisions=decisions,structural_pitch_meter_invariance_queries=structural_meter_invariance_queries,source_and_F5_retention=comparisons,maximum_full_vs_cached_selected_probability_error=max_cache_probability_error,probability_atol=2e-5,optimizer_updates=0,reserved_model_queries=0,music_quality_verified=False,installed=False,promoted=False)
 (ROOT/'training/reports/studio-pitch-meter-v262-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
