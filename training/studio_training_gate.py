"""Fail-closed pilot gates: optimizer activity alone is never effectiveness."""
def evaluate_gate(control,candidate,config):
 def mean_dev(result,head,field):
  rows=[r for r in result['final']['development'] if r['requested_length'] in config['dev_lengths']]
  if len(rows)!=len(config['dev_lengths']):raise ValueError('Missing development history lengths')
  values=[next(h[field] for h in row['heads'] if h['head']==head) for row in rows]
  if any(v is None for v in values):raise ValueError('Missing development metric')
  return sum(values)/len(values)
 c=control['final']['sketches'];t=candidate['final']['sketches']
 if [(x['case'],x['prefix']) for x in c]!=[(x['case'],x['prefix']) for x in t] or len(t)!=12:raise ValueError('Mismatched frozen sketches')
 checks={};checks['all_complete24']=all(x['complete24'] for x in t)
 checks['no_same8_or_AB8']=all(not(x['same8'] or x['alternating8']) for x in t)
 for flag in ('same4','constant_interval8','same_direction12'):checks['no_new_'+flag]=all(not y[flag] or x[flag] for x,y in zip(c,t))
 checks['dev_pitch_CE_not_worse']=mean_dev(candidate,0,'cross_entropy')<=mean_dev(control,0,'cross_entropy')+1e-9
 for head in (0,2,4):checks['dev_accuracy_retained_'+str(head)]=mean_dev(candidate,head,'accuracy')>=mean_dev(control,head,'accuracy')-(config['dev_pitch_accuracy_max_drop'] if head==0 else config.get('dev_duration_and_onset_accuracy_max_drop',config['dev_pitch_accuracy_max_drop']))-1e-9
 for field in ('pitch_accuracy','repeat_accuracy','change_accuracy'):checks['source_retained_'+field]=candidate['final']['source'][field]>=control['final']['source'][field]-config['source_pitch_repeat_and_change_accuracy_max_drop']-1e-9
 resolved=sum((not x['complete24'] or x['same8'] or x['alternating8']) and y['complete24'] and not(y['same8'] or y['alternating8']) for x,y in zip(c,t))
 gain=mean_dev(control,0,'cross_entropy')-mean_dev(candidate,0,'cross_entropy')
 # Activity, identical output, or tiny numeric drift alone is not a benefit.
 benefit=resolved>0 or gain>=.02
 return dict(structural_and_retention_checks=checks,all_screen_checks_passed=all(checks.values()),resolved_sketches=resolved,dev_pitch_CE_gain=gain,observed_technical_benefit=benefit,pilot_effective=all(checks.values()) and benefit,music_quality_verified=False,interpretation='Fixed-task technical screen, not proof of listening quality or broad style generalization.')
