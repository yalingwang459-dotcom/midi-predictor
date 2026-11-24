"""Frozen timing/meter counterfactual replay, never a runtime repair or teacher."""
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

def observed_inputs(model,notes,meter):
 q=prepare_history(midi_note_history(notes,meter));x=model.embed(q['sequence']).clone();x[-1,31:33]=0;x[-1,33:35]=x.new_tensor(q['visible']);return x

def signature(x,rounded=False):
 a=x.detach().numpy().copy()
 if rounded:a=a.round(6);a[a==0]=0.
 return hashlib.sha256(str(tuple(a.shape)).encode()+a.tobytes()).hexdigest()

def histories(prefix,events,raw,step,arm):
 notes=[dict(x) for x in prefix];meter=[6,8] if arm in ('native_six_eight','grid_six_eight') else [4,4]
 for i,event in enumerate(events[:step]):
  n=dict(event)
  if arm=='gap_replay':n['start_beat']=float(Q(str(notes[-1]['start_beat']))+Q(str(notes[-1]['duration_beats']))+Q(str(raw[i]['wait_head_gap'])))
  elif arm in ('grid_four_four','grid_six_eight'):n['start_beat']=notes[-1]['start_beat']+.5;n['duration_beats']=.5
  notes.append(n)
 return notes,meter

def main():
 torch.set_num_threads(1);basepath=ROOT/'training/reports/studio-prefix-contrast-v259.json';base=json.loads(basepath.read_text());old,_,_=load_candidates(ROOT);lines=old+admit_solo(ROOT)+admit_horn(ROOT);vp=ROOT/'training/reports/studio-prefix-contrast-v258-protocol.json';v=json.loads(vp.read_text())['vocab'];specs=[];models=[]
 for run in base['runs']:
  path=ROOT/f"training/research-archives/studio-prefix-contrast-v258/{run['arm']}-{run['seed']}-256.pt";assert sha(path)==run['checkpoint_sha256'];m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval();models.append(m);specs.append(dict(arm=run['arm'],seed=run['seed'],path=str(path.relative_to(ROOT)),sha256=sha(path),baseline_trace_path=run['trace_path'],baseline_trace_sha256=run['trace_sha256']))
 pp=ROOT/'training/reports/studio-timing-feedback-v260-protocol.json';arms=['native','gap_replay','grid_four_four','native_six_eight','grid_six_eight'];p=dict(date='2026-11-24',models=specs,baseline_report_sha256=sha(basepath),vocab_protocol_sha256=sha(vp),arms=arms,steps=24,prefix_lengths=[1,4,12],source_positions=sum(len(l['targets']) for l in lines),source_candidate_sha256=[sha(ROOT/'training/research-archives'/name/'candidates.json.gz') for name in ('studio-midi-v196','studio-solo-flute-v239','studio-horn-spans-v251')],design='Replay all accepted prior F5pitches without choosing any new counterfactual notes. At each decision, construct history ONLYfrom given prefix and already accepted source-trace events<step. Native retains all timing/meter. gap_replay replaces prior generated onsets by preceding known duration plus ORIGINALtrace wait-head gap, keeps actual pitch/duration. grid arms use supplied half-beat grid for generated onsets/durations; meter arms use6/8only as an explicit diagnostic. Same pitch history in every arm, no future trace access or invented correct successor, no model update/retry/runtime intervention. Query full history once perarm/model/decision. Native classes and probabilities must reproduce saved traces. Diagnose relative local4observed-input support using reference source_ce17embedding and all18266current TRAINpositions (only windows with4realnotes). Exact and rounded6fingerprints are signatures only; no actual rounding. Separately count current source-positive timing vocabulary labels, not all historical training.',limits='Counterfactual input sensitivity is not a recommendation to force a grid/meter or a proof of aesthetic correctness/sole loop cause. No independent source or listening result. Local4support ignores older context and is not full-state support; no exact match is not proof of generalization failure. Current source-positive class count0does not mean a category never occurred in ancestral model training/vocabulary.',optimizer_updates=0,reserved_model_queries=0,installed=False,promoted=False)
 if pp.exists():assert json.loads(pp.read_text())==p
 else:pp.write_text(json.dumps(p,indent=2)+'\n')
 folder=ROOT/'training/research-archives/studio-timing-feedback-v260';folder.mkdir(exist_ok=True);reference=models[0];exact=defaultdict(Counter);rounded=defaultdict(Counter);timing={k:Counter() for k in ('durations','waits','deltas')};repeat_meter=Counter()
 with torch.inference_mode():
  for l in lines:
   for i,t in enumerate(l['targets']):
    for key,field in [('durations','duration_quarters'),('waits','silence_quarters'),('deltas','onset_delta_quarters')]:timing[key][str(Q(t[field]))]+=1
    if i<3:continue
    notes,_=runtime_window_notes(l['notes'],i,4,l['meter']);x=observed_inputs(reference,notes,l['meter']);exact[signature(x)][t['pitch_interval']]+=1;rounded[signature(x,True)][t['pitch_interval']]+=1
    if len({n['pitch'] for n in notes})==1:repeat_meter[str(l['meter'])]+=1
  summaries=[];runs=[]
  for spec,m in zip(specs,models):
   assert sha(ROOT/spec['baseline_trace_path'])==spec['baseline_trace_sha256'];trace=json.loads(gzip.decompress((ROOT/spec['baseline_trace_path']).read_bytes()));rows=[]
   for probe in trace['F5_probes']:
    prefix=[dict(pitch=77,start_beat=i*.5,duration_beats=.5,velocity=80) for i in range(probe['prefix_length'])]
    for step,attempt in enumerate(probe['attempts']):
     for arm in arms:
      notes,meter=histories(prefix,probe['events'],probe['raw'],step,arm);assert [n['pitch'] for n in notes]==[n['pitch'] for n in prefix+probe['events'][:step]];_,z=m.cache_init(midi_note_history(notes,meter));classes=[int(head[0].argmax()) for head in z];prob=z[0][0].double().softmax(-1)
      if arm=='native':assert classes==attempt['classes'];assert abs(float(prob[classes[0]])-attempt['heads'][0]['selected_probability'])<2e-5
      source=None
      if len(notes)>=4:
       x=observed_inputs(reference,notes[-4:],meter);a=exact.get(signature(x),Counter());b=rounded.get(signature(x,True),Counter());source=dict(exact_matches=sum(a.values()),exact_actual_next_repeats=a[0],rounded_matches=sum(b.values()),rounded_actual_next_repeats=b[0])
      gap=notes[-1]['start_beat']-notes[-2]['start_beat']-notes[-2]['duration_beats'] if len(notes)>1 else None
      values={key:str(Q(v[key][classes[k]])) for key,k in [('durations',2),('waits',3),('deltas',4)]};rows.append(dict(prefix_length=probe['prefix_length'],step=step,arm=arm,classes=classes,probability_repeat=float(prob[127]),modal_interval=classes[0]-127,last_observed_gap=gap,source_local4=source,selected_timing=values,current_source_positive_class_counts={key:timing[key][value] for key,value in values.items()}))
   path=folder/f"{spec['arm']}-{spec['seed']}.json.gz";path.write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0));runs.append(dict(**spec,trace_path=str(path.relative_to(ROOT)),trace_sha256=sha(path)))
   for length in p['prefix_lengths']:
    native={x['step']:x for x in rows if x['prefix_length']==length and x['arm']=='native'}
    for arm in arms:
     xs=[x for x in rows if x['prefix_length']==length and x['arm']==arm];n=len(xs);support=[x['source_local4'] for x in xs if x['source_local4'] is not None];summaries.append(dict(model_arm=spec['arm'],seed=spec['seed'],prefix_length=length,input_arm=arm,queries=n,modal_same_pitch=sum(x['modal_interval']==0 for x in xs),pitch_modal_changed_from_native=sum(x['modal_interval']!=native[x['step']]['modal_interval'] for x in xs),mean_repeat_probability=sum(x['probability_repeat'] for x in xs)/n,mean_repeat_probability_change_from_native=sum(x['probability_repeat']-native[x['step']]['probability_repeat'] for x in xs)/n,local4_evaluated=len(support),local4_exact_supported=sum(x['exact_matches']>0 for x in support),local4_rounded_supported=sum(x['rounded_matches']>0 for x in support),last_observed_overlap_queries=sum(x['last_observed_gap'] is not None and x['last_observed_gap'] < -1e-8 for x in xs),selected_onset_classes_with_zero_current_source_positives=sum(x['current_source_positive_class_counts']['deltas']==0 for x in xs)))
   print('FINISHED',spec['arm'],spec['seed'],len(rows),flush=True)
  out=dict(complete=True,protocol_sha256=sha(pp),source_positions=p['source_positions'],source_four_same_note_contexts_by_meter=dict(repeat_meter),runs=runs,summary=summaries,queries=sum(3*24*len(arms) for _ in runs),optimizer_updates=0,reserved_model_queries=0,music_quality_verified=False,installed=False,promoted=False);(ROOT/'training/reports/studio-timing-feedback-v260.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
