"""API-shaped raw cached continuation, no source futures or output correction."""
from fractions import Fraction as Q
import torch
from .midi_observation import midi_note_history
from .attack_onset_delta import decode_onset_candidate
from .studio_task_learning import flags
from .probability_note_selection import select_heads

def project_limit(meter):return 64*meter[0]*4/meter[1]

def probability_probe(model,prefix,meter,vocab,mode,generator=None,steps=24,check_steps=(0,7,15,23),timing_contract='delta'):
 if not prefix or steps<1:raise ValueError('Nonempty observed prefix required')
 notes=[dict(n) for n in prefix];limit=project_limit(meter)
 if any(n['start_beat']+n['duration_beats']>limit for n in notes):raise ValueError('Observed prefix outside frontend64bar project')
 cache,z=model.cache_init(midi_note_history(notes,meter));generated=[];classes_log=[];attempts=[];sampling_mismatches=0;stop='completed';mismatches=0;max_error=0.;frontend_near_boundary=0
 for step in range(steps):
  if step in check_steps:
   _,rebuilt=model.cache_init(midi_note_history(notes,meter));mismatches+=int(any(int(a[0].argmax())!=int(b[0].argmax()) for a,b in zip(z,rebuilt)));max_error=max(max_error,max(float((a-b).abs().max()) for a,b in zip(z,rebuilt)))
  draws=torch.rand(5,dtype=torch.float64,generator=generator).tolist() if mode!='greedy' else None;classes,statistics=select_heads(z,mode,draws);event=cache['event'];attempts.append(dict(step=step,classes=classes,uniforms=draws,heads=statistics))
  if step in check_steps:
   other,_=select_heads(rebuilt,mode,draws);sampling_mismatches+=int(other!=classes)
  try:
   if timing_contract=='gap':
    from .gap_only_clock import decode_gap_candidate
    pred=decode_gap_candidate(classes,event,vocab)
   elif timing_contract=='delta':pred=decode_onset_candidate(classes,dict(pitch=event['pitch'],is_grace=False,pending_tie=True,onset_quarters=event['onset_quarters']),vocab['durations'],vocab['waits'],vocab['deltas'])
   else:raise ValueError('Unknown timing contract')
  except ValueError as error:stop=str(error);break
  if pred['onset_quarters'] is None:stop='unsupported_grace_timing';break
  start=float(Q(pred['onset_quarters']));duration=float(Q(pred['notated_duration_quarters']))
  if start<=notes[-1]['start_beat'] or start+duration>limit+1e-8:stop='raw_output_outside_backend64bar_range';break
  if start+duration>limit:frontend_near_boundary+=1;stop='raw_output_outside_strict_frontend64bar_range';break
  previous=notes[-1];gap=start-previous['start_beat']-previous['duration_beats'];wait=float(Q(vocab['waits'][classes[3]]));note=dict(pitch=pred['pitch'],start_beat=start,duration_beats=duration,velocity=previous['velocity']);generated.append(note);classes_log.append(dict(classes=classes,overlap_with_previous=gap < -1e-8,actual_gap=gap,wait_head_gap=wait,timing_head_disagreement=abs(max(0.,gap)-wait)>1e-7));notes.append(note)
  if step+1<steps:
   new=midi_note_history(notes[-2:],meter)[-1];cache,z=model.cache_advance(cache,new)
 pitches=[n['pitch'] for n in generated]
 return dict(mode=mode,attempts=attempts,sampling_cache_mismatches=sampling_mismatches,pitches=pitches,events=generated,raw=classes_log,stop=stop,complete24=len(generated)==24,generated_count=len(generated),requested_steps=steps,**flags(pitches),overlap_events=sum(x['overlap_with_previous'] for x in classes_log),timing_head_disagreements=sum(x['timing_head_disagreement'] for x in classes_log),duration_class_count=len({x['classes'][2] for x in classes_log}),onset_class_count=len({round(n['start_beat']-p['start_beat'],9) for p,n in zip(prefix[-1:]+generated,generated)}) if timing_contract=='gap' else len({x['classes'][4] for x in classes_log}),cache_checked_steps=[s for s in check_steps if s<min(len(generated)+1,steps)],cache_argmax_mismatches=mismatches,max_cache_logit_error=max_error,strict_frontend_boundary_rejections=frontend_near_boundary)
