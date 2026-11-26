"""Frozen-history context audit; no sampling, training, deployment or output fixes."""
import hashlib,importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('prev',ROOT/'scripts/train-context-replay-v308.py');prev=importlib.util.module_from_spec(sp);sp.loader.exec_module(prev)
from training.notochord_packed_context import pitch_logits

NAMES=[f'{base}-stream{stream}' for base in ('legacy-case10','short1-input0','short2-input9','Rieding-movement1') for stream in (17,29)]

def first_pattern(pitches,kind):
 width=4 if kind=='same4' else 8
 for end in range(width-1,len(pitches)):
  ps=pitches[end-width+1:end+1]
  if kind.startswith('same') and len(set(ps))==1:return end
  if kind=='alternating8' and ps[0]!=ps[1] and all(p==ps[i%2] for i,p in enumerate(ps)):return end
 return None

def chronology(label,records,cases):
 out=[]
 for record in records:
  n=len(cases[record['name']]['events'])//2;ps=[p['on']['pitch'] for p in record['pairs']]
  for kind in ('same4','same8','alternating8'):
   end=first_pattern(ps,kind);assert (end is not None)==record['flags'][kind]
   if end is not None:out.append(dict(model=label,name=record['name'],suite=record['suite'],kind=kind,generated_note_number=end+1,history_notes_before_completing_pattern=n+end,within_training_max16=n+end<=16))
 return out

def native_logits(model):
 x=(model.h_proj(model.h)+model.instrument_emb(torch.ones(1,1,dtype=torch.long))).tanh()
 return model.projection('p')(x).reshape(-1)

def model_specs():
 parent=json.loads((ROOT/'training/reports/retention-v309-training.json').read_text());specs=[dict(label='parent',delta=None,records=parent['parent_native'])]
 for version,label in [('retention-v309','retention'),('repeat-phase-v311','phase')]:
  report=json.loads((ROOT/f'training/reports/{version}-training.json').read_text())
  for run in report['results']:specs.append(dict(label=label+str(run['seed']),delta=run['checkpoints'][-1],records=run['native']))
 return specs

def main():
 torch.use_deterministic_algorithms(True);torch.set_num_threads(1);cases,_=prev.prior.cases_and_parent();cases={c['name']:c for c in cases};assert all(n in cases for n in NAMES);specs=model_specs();protocol=dict(date='2026-11-26',optimizer_updates=0,new_sampled_notes=0,models=[dict(label=s['label'],delta_sha256=s['delta']['delta_sha256'] if s['delta'] else None) for s in specs],selected_case_names=NAMES,selected_history_pairs=5*8*24,failed_precheck_sha256=prev.sha(ROOT/'training/reports/context-alignment-v312-precheck-failure.json'),chronology_all_cases_per_model=110,design='Samefrozenhistories:rawnativecache/fullreplay;packedfullraw;packedfullfirstonsetrebased0;packedlast16firstonset0. Separateleadingclockfromtruncation. Nativefullzero replayatsteps0/16/23. No newoutputs, optimizer or Studiochange.',tolerance_max_absolute_logits=2e-5,scope='Selected8previouslyinspected streams include failures andRieding. No independent musicality/generalization result. Context difference past16 is a hypothesis, not automatically a bug/cause. Studio runs a different unreleased-to-Notochord research backend.',implementation_sha256=prev.sha(Path(__file__)),helper_sha256=prev.sha(ROOT/'training/notochord_packed_context.py'),input_report_sha256={v:prev.sha(ROOT/f'training/reports/{v}-training.json') for v in ('retention-v309','repeat-phase-v311')})
 pp=ROOT/'training/reports/context-clock-v313-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 obj,_=prev.prior.previous.prior.loader.safe_checkpoint();core=prev.prior.previous.prior.loader.core_module();results=[];all_chronology=[];max_full=0.;max_reset=0.;max_short=0.;max_zero_replay=0.;queries=0
 with torch.inference_mode():
  for spec in specs:
   model=core.Notochord(**obj['kw']['model']);state=dict(obj['model_state'])
   if spec['delta']:
    cp=spec['delta'];assert prev.sha(Path(cp['delta']))==cp['delta_sha256'];state.update(prev.load_file(cp['delta']))
   model.load_state_dict(state,strict=True);model.eval();all_chronology.extend(chronology(spec['label'],spec['records'],cases))
   for record in spec['records']:
    if record['name'] not in NAMES:continue
    assert len(record['pairs'])==24 and record['error'] is None;torch.set_num_threads(1);model.reset();prefix=[dict(e) for e in cases[record['name']]['events']]
    for e in prefix:model.feed(**e)
    histories=[];cached=[]
    for pair in record['pairs']:
     histories.append([dict(e) for e in prefix]);cached.append(native_logits(model).clone());model.feed(**pair['on']);model.feed(**pair['off']);prefix.extend([dict(pair['on']),dict(pair['off'])])
    cached=torch.stack(cached)
    for step in (0,16,23):
     model.reset()
     for event in histories[step]:model.feed(**event)
     diff=float((native_logits(model)-cached[step]).abs().max());max_reset=max(max_reset,diff);assert diff<2e-5
    cropped=[];rebased=[]
    for history in histories:
     zero=[dict(e) for e in history];zero[0]['time']=0.;rebased.append(zero)
     selected=[dict(e) for e in history[-32:]];selected[0]['time']=0.;assert len(selected)%2==0 and selected[0]['vel']>0 and selected[-1]['vel']==0;cropped.append(selected)
    torch.set_num_threads(4);full=pitch_logits(model,histories);zero_full=pitch_logits(model,rebased);window=pitch_logits(model,cropped);diffs=(full-cached).abs().max(-1).values;max_full=max(max_full,float(diffs.max()));assert float(diffs.max())<2e-5
    torch.set_num_threads(1)
    for index in (0,16,23):
     model.reset()
     for event in rebased[index]:model.feed(**event)
     d=float((native_logits(model)-zero_full[index]).abs().max());max_zero_replay=max(max_zero_replay,d);assert d<2e-5
    lp=cached[:,:128].log_softmax(-1);zlp=zero_full[:,:128].log_softmax(-1);wlp=window[:,:128].log_softmax(-1);p=lp.exp();z=zlp.exp();q=wlp.exp();steps=[]
    for step,history in enumerate(histories):
     n=len(history)//2;diff=float((cached[step]-window[step]).abs().max());last=history[-2]['pitch'];assert history[-1]['pitch']==last
     trunc_diff=float((zero_full[step]-window[step]).abs().max())
     if n<=16:max_short=max(max_short,trunc_diff);assert trunc_diff<2e-5
     steps.append(dict(step=step,history_notes=n,window_notes=min(n,16),native_vs_batched_full_logit_error=float(diffs[step]),native_vs_window_max_logit_difference=diff,fullzero_vs_window_max_logit_difference=trunc_diff,initial_onset_delta_seconds=history[0]['time'],leading_clock_total_variation=float(.5*(p[step]-z[step]).abs().sum()),truncation_total_variation=float(.5*(z[step]-q[step]).abs().sum()),distribution_total_variation=float(.5*(p[step]-q[step]).abs().sum()),kl_full_to_window=float((p[step]*(lp[step]-wlp[step])).sum()),last_observed_pitch=last,native_repeat_probability=float(p[step,last]),fullzero_repeat_probability=float(z[step,last]),fullzero_top1=int(z[step].argmax()),window_repeat_probability=float(q[step,last]),native_top1=int(p[step].argmax()),window_top1=int(q[step].argmax())))
    results.append(dict(model=spec['label'],name=record['name'],suite=record['suite'],steps=steps));queries+=24;print('AUDITED',spec['label'],record['name'],flush=True)
 counts={}
 for label in [s['label'] for s in specs]:
  counts[label]={}
  for kind in ('same4','same8','alternating8'):
   rows=[x for x in all_chronology if x['model']==label and x['kind']==kind];counts[label][kind]=dict(trajectories=len(rows),completes_at_history16_or_less=sum(x['within_training_max16'] for x in rows),completes_after_history16=sum(not x['within_training_max16'] for x in rows))
 windows=[x for r in results for x in r['steps'] if x['history_notes']>16]
 clock_inventory=[dict(name=c['name'],input_notes=len(c['events'])//2,first_onset_delta_seconds=c['events'][0]['time']) for c in cases.values()]
 out=dict(complete=True,initial_clock_inventory=clock_inventory,zero_start_native_replay_vs_packed_max_logit_error=max_zero_replay,optimizer_updates=0,new_sampled_notes=0,frozen_prediction_steps_queried=queries,full_cache_vs_batched_max_logit_error=max_full,reset_full_replay_max_logit_error=max_reset,window_vs_fullzero_within16_max_logit_error=max_short,after16=dict(n=len(windows),mean_distribution_total_variation=sum(x['distribution_total_variation'] for x in windows)/len(windows),top1_changes=sum(x['native_top1']!=x['window_top1'] for x in windows),mean_truncation_tv=sum(x['truncation_total_variation'] for x in windows)/len(windows),top1_changes_truncation_only=sum(x['fullzero_top1']!=x['window_top1'] for x in windows)),all_frozen_trajectory_chronology=counts,loop_chronology=all_chronology,selected_frozen_history_comparisons=results,installed=False,music_quality_verified=False,interpretation='Separateinitialclocknormalizationfrompast16truncation. Within16 equality requires the same clock. Earlierloopsruleoutpast16truncationasthesolecause;zero-clockearlierloopsalsoruleoutnonzeroinitialclockasthesolecause. No alternate sampling or evidence that resetting fixes musicality.')
 (ROOT/'training/reports/context-clock-v313-audit.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
