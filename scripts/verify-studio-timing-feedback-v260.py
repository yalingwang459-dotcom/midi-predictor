"""Independent causal counterfactual reconstruction, local support and all queries."""
import json,gzip,sys,hashlib
from pathlib import Path
from collections import defaultdict,Counter
from fractions import Fraction as Q
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha,load_candidates
from training.solo_flute_trial import admit_solo
from training.horn_span_sources import admit_horn
from training.relative_midi_model import RelativeMidiModel
from training.midi_observation import midi_note_history,runtime_window_notes
from training.batched_midi_queries import prepare_history

def sig(m,notes,meter,rounded):
 q=prepare_history(midi_note_history(notes,meter));x=m.embed(q['sequence']).clone();x[-1,31:33]=0.;x[-1,33:35]=x.new_tensor(q['visible']);a=x.numpy().copy()
 if rounded:a=a.round(6);a[a==0]=0.
 return hashlib.sha256(str(tuple(a.shape)).encode()+a.tobytes()).hexdigest()
def main():
 torch.set_num_threads(1);pp=ROOT/'training/reports/studio-timing-feedback-v260-protocol.json';p=json.loads(pp.read_text());rp=ROOT/'training/reports/studio-timing-feedback-v260.json';r=json.loads(rp.read_text());assert sha(pp)==r['protocol_sha256'];v=json.loads((ROOT/'training/reports/studio-prefix-contrast-v258-protocol.json').read_text())['vocab'];old,_,_=load_candidates(ROOT);lines=old+admit_solo(ROOT)+admit_horn(ROOT);reference=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);reference.load_state_dict(torch.load(ROOT/p['models'][0]['path'],weights_only=False)['model']);reference.eval();tables=[defaultdict(Counter),defaultdict(Counter)];timing={k:Counter() for k in ('durations','waits','deltas')};meters=Counter();queries=source_positions=0
 with torch.inference_mode():
  for l in lines:
   for i,t in enumerate(l['targets']):
    source_positions+=1
    for key,field in [('durations','duration_quarters'),('waits','silence_quarters'),('deltas','onset_delta_quarters')]:timing[key][str(Q(t[field]))]+=1
    if i<3:continue
    notes,_=runtime_window_notes(l['notes'],i,4,l['meter'])
    for rounded,table in zip((False,True),tables):table[sig(reference,notes,l['meter'],rounded)][t['pitch_interval']]+=1
    if len({n['pitch'] for n in notes})==1:meters[str(l['meter'])]+=1
  assert source_positions==r['source_positions']==18266 and dict(meters)==r['source_four_same_note_contexts_by_meter']
  for run in r['runs']:
   assert sha(ROOT/run['path'])==run['sha256'];assert sha(ROOT/run['trace_path'])==run['trace_sha256'];assert sha(ROOT/run['baseline_trace_path'])==run['baseline_trace_sha256'];m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(torch.load(ROOT/run['path'],weights_only=False)['model']);m.eval();base=json.loads(gzip.decompress((ROOT/run['baseline_trace_path']).read_bytes()));probes={x['prefix_length']:x for x in base['F5_probes']};rows=json.loads(gzip.decompress((ROOT/run['trace_path']).read_bytes()));assert len(rows)==360
   for row in rows:
    length=row['prefix_length'];step=row['step'];arm=row['arm'];probe=probes[length];notes=[dict(pitch=77,start_beat=i*.5,duration_beats=.5,velocity=80) for i in range(length)];meter=[6,8] if arm.endswith('six_eight') else [4,4]
    for i in range(step):
     n=dict(probe['events'][i])
     if arm=='gap_replay':n['start_beat']=float(Q(str(notes[-1]['start_beat']))+Q(str(notes[-1]['duration_beats']))+Q(str(probe['raw'][i]['wait_head_gap'])))
     elif arm.startswith('grid_'):n.update(start_beat=notes[-1]['start_beat']+.5,duration_beats=.5)
     notes.append(n)
    assert len(notes)==length+step;assert [x['pitch'] for x in notes]==[77]*length+[x['pitch'] for x in probe['events'][:step]];_,z=m.cache_init(midi_note_history(notes,meter));classes=[int(x[0].argmax()) for x in z];assert classes==row['classes'];prob=z[0][0].double().softmax(-1);assert abs(float(prob[127])-row['probability_repeat'])<1e-9
    if arm=='native':assert classes==probe['attempts'][step]['classes']
    if len(notes)>=4:
     matched=[table.get(sig(reference,notes[-4:],meter,rounded),Counter()) for rounded,table in zip((False,True),tables)];assert row['source_local4']==dict(exact_matches=sum(matched[0].values()),exact_actual_next_repeats=matched[0][0],rounded_matches=sum(matched[1].values()),rounded_actual_next_repeats=matched[1][0])
    else:assert row['source_local4'] is None
    for key,k in [('durations',2),('waits',3),('deltas',4)]:assert row['selected_timing'][key]==str(Q(v[key][classes[k]])) and row['current_source_positive_class_counts'][key]==timing[key][str(Q(v[key][classes[k]]))]
    gap=notes[-1]['start_beat']-notes[-2]['start_beat']-notes[-2]['duration_beats'] if len(notes)>1 else None;assert row['last_observed_gap']==gap
    if arm in ('gap_replay','grid_four_four','grid_six_eight'):assert gap is None or gap>=-1e-8
    queries+=1
   for sm in [x for x in r['summary'] if x['model_arm']==run['arm'] and x['seed']==run['seed']]:
    xs=[x for x in rows if x['prefix_length']==sm['prefix_length'] and x['arm']==sm['input_arm']];native={x['step']:x for x in rows if x['prefix_length']==sm['prefix_length'] and x['arm']=='native'};assert sm['queries']==len(xs) and sm['modal_same_pitch']==sum(x['modal_interval']==0 for x in xs);assert sm['pitch_modal_changed_from_native']==sum(x['modal_interval']!=native[x['step']]['modal_interval'] for x in xs);assert abs(sm['mean_repeat_probability']-sum(x['probability_repeat'] for x in xs)/len(xs))<1e-9
 out=dict(complete=True,report_sha256=sha(rp),source_positions_verified=source_positions,all_counterfactual_queries_reproduced=queries,all_native_classes_reproduced=True,all_histories_use_only_observed_prefix_and_prior_events=True,all_local4_support_and_timing_class_counts_verified=True,optimizer_updates=0,reserved_model_queries=0,music_quality_verified=False,installed=False,promoted=False);(ROOT/'training/reports/studio-timing-feedback-v260-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
