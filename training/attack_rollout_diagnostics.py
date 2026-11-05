"""Descriptive raw-rollout diagnostics, never generation rules or aesthetic scores."""
def repetitions(sequence,period):
 run=best=0
 for i,value in enumerate(sequence):
  run=run+1 if i>=period and value==sequence[i-period] else 0;best=max(best,run)
 return (best+period)//period if best else (1 if sequence else 0)

def diagnose(events):
 pitches=[e['pitch'] for e in events];same=best=0;prior=None
 for pitch in pitches:
  same=same+1 if pitch==prior else 1;best=max(best,same);prior=pitch
 step_run=step_best=0;previous_sign=0
 for a,b in zip(pitches,pitches[1:]):
  delta=b-a;sign=1 if delta>0 else -1
  if abs(delta) in (1,2):step_run=step_run+1 if previous_sign==sign and step_run else 2;previous_sign=sign;step_best=max(step_best,step_run)
  else:step_run=0;previous_sign=0
 full=[(e['pitch'],e['role'],e['written_duration_quarters'],e['wait_quarters']) for e in events]
 return dict(attacks=len(events),longest_same_pitch_run=best,pitch_min=min(pitches) if pitches else None,pitch_max=max(pitches) if pitches else None,physical_midi_bound_attacks=sum(p in (0,127) for p in pitches),longest_stepwise_same_direction_notes=step_best,pitch_cycles=[dict(period_attacks=p,maximum_full_repetitions=repetitions(pitches,p)) for p in range(2,9)],event_cycles=[dict(period_attacks=p,maximum_full_repetitions=repetitions(full,p)) for p in range(2,9)])
