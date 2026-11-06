#!/usr/bin/env python3
"""Frozen v94 source-prefix vs self-prefix distributions, no optimizer updates."""
import gzip,hashlib,importlib.util,json,random,sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from safetensors.torch import load_file
from training.relative_written_attack import representation_features
from training.observed_meter import advance,vector
from training.meter_written_attack import MeterWrittenModel
from training.pitch_distribution_audit import describe,js_divergence,aggregate,trajectory_onsets
ROOT=Path(__file__).resolve().parents[1]
def helper():
 spec=importlib.util.spec_from_file_location('v94',ROOT/'scripts/train-meter-attacks-v94.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def save_report(report):
 archive=ROOT/'training/research-archives/feedback-distributions-v95';archive.mkdir(exist_ok=True);cases=[]
 for model in report['results']:
  for case in model.pop('cases'):cases.append(dict(seed=model['seed'],variant=model['variant'],**case))
  model['traced_cases']=sum(c['seed']==model['seed'] and c['variant']==model['variant'] for c in cases)
 raw=''.join(json.dumps(c,separators=(',',':'))+'\n' for c in cases).encode();file=archive/'prefix-traces.jsonl.gz'
 with file.open('wb') as stream:
  with gzip.GzipFile(filename='',fileobj=stream,mode='wb',mtime=0) as z:z.write(raw)
 assert gzip.decompress(file.read_bytes())==raw
 report['trace_archive']=str(file.relative_to(ROOT));report['trace_uncompressed_sha256']=hashlib.sha256(raw).hexdigest();report['trace_cases']=len(cases)
 (ROOT/'training/reports/feedback-distributions-v95-audit.json').write_text(json.dumps(report,indent=2)+'\n')

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);base=helper();old=json.loads((ROOT/'training/reports/meter-attacks-v94-training.json').read_text());p=old['protocol'];raw=gzip.decompress((ROOT/'training/research-archives/spacing-events-v90/review-records.jsonl.gz').read_bytes());assert hashlib.sha256(raw).hexdigest()==p['data_sha256'];rows=[json.loads(line) for line in raw.splitlines()];full,timings,states,audit,hashes=base.prepare(rows);assert hashes==p['source_hashes'];val=[i for i,r in enumerate(rows) if r['canonical_work'] in p['validation_work_groups']];train=[i for i,r in enumerate(rows) if r['canonical_work'] in p['train_work_groups']];lookup={(r['canonical_work'],r['source_line'],r['source_target_event_index']):i for i,r in enumerate(rows)};links={(r['canonical_work'],r['source_line'],r['source_previous_event_index']):i for i,r in enumerate(rows)};roster=[lookup[r['canonical_work'],r['source_line'],r['source_target_event_index']] for r in p['roster']]
 train_hist=Counter(rows[i]['target']['pitch']-rows[i]['observed'][-1]['pitch'] for i in train);mode=train_hist.most_common(1)[0][0];val_actual=[rows[i]['target']['pitch']-rows[i]['observed'][-1]['pitch'] for i in val]
 protocol=dict(source_report_sha256=hashlib.sha256((ROOT/'training/reports/meter-attacks-v94-training.json').read_bytes()).hexdigest(),data_sha256=p['data_sha256'],models=[{k:m[k] for k in ['seed','variant','weight_path','weight_sha256']} for m in old['results']],roster=p['roster'],teacher_prefixes='All1673unique validation targets, plus source-link following for paired paths.',self_prefixes='Replay ALL saved21x96rollouts/model, assert every attack identical; no regeneration selection.',metrics='Actual masked policy summary and unmasked-head JS divergence; do not score a divergent generated prefix against a unique source continuation.',older_pitch_ablation='Fixed seed95017 shuffles older attack pitches only; last attack, roles, durations and observed timing remain unchanged. Diagnostic OOD query, not a valid composed alternative or training label.',optimizer_updates=0)
 (ROOT/'training/reports/feedback-distributions-v95-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');results=[]
 for model in old['results']:
  file=ROOT/model['weight_path'];assert hashlib.sha256(file.read_bytes()).hexdigest()==model['weight_sha256'];m=MeterWrittenModel(len(p['durations']),len(p['waits']));m.load_state_dict(load_file(str(file)));m.eval();on=model['variant']=='meter_on';source_stats={};source_logits={};ablation=[]
  with torch.no_grad():
   for i in val:
    v=full[i] if on else [t[:3]+[0.]*5 for t in full[i]];x=torch.tensor([v]);logits=m(x,torch.tensor([len(v)]))[0][0];masked=logits.clone();steps=rows[i]['observed'][-1]['pitch']+torch.arange(255)-127;masked[(steps<0)|(steps>127)]=-1e9;source_stats[i]=describe(masked);source_logits[i]=logits
    # Permute only older pitch-bearing observed events, not the latest anchor.
    tokens=[dict(t) for t in rows[i]['observed']];ids=[j for j,t in enumerate(tokens[:-1]) if t['pitch'] is not None];values=[tokens[j]['pitch'] for j in ids];random.Random(95017+i).shuffle(values)
    for j,value in zip(ids,values):tokens[j]['pitch']=value
    vv=[a+(b if on else [0.]*5) for a,b in zip(representation_features(tokens,'relative'),timings[i])];changed=m(torch.tensor([vv]),torch.tensor([len(vv)]))[0][0];cm=changed.clone();cm[(steps<0)|(steps>127)]=-1e9;ablation.append(dict(older_attack_count=len(ids),top_choice_changed=int(masked.argmax()!=cm.argmax()),raw_js=js_divergence(logits,changed)))
   cases=[];self_stats=[];paired=[]
   for k,origin in enumerate(roster):
    context=list(rows[origin]['observed']);timing=list(timings[origin]);meter=states[origin]['meter'];phase=states[origin]['phase_quarters'];source_i=origin;steps_report=[];seen_bound=False
    for step,saved in enumerate(model['rollouts'][k]['events']):
     vv=[a+(b if on else [0.]*5) for a,b in zip(representation_features(context,'relative'),timing)];z=m(torch.tensor([vv]),torch.tensor([len(vv)]));logits=z[0][0];physical=context[-1]['pitch']+torch.arange(255)-127;masked=logits.clone();masked[(physical<0)|(physical>127)]=-1e9;stats=describe(masked);self_stats.append(stats);interval=int(masked.argmax())-127;role,d,w=[int(head[0].argmax()) for head in z[1:]];assert d!=0 and w!=0
     token=dict(role='grace' if role else 'note',pitch=context[-1]['pitch']+interval,written_duration_quarters=p['durations'][d]);event=dict(**token,wait_quarters=p['waits'][w]);assert event==saved
     item=dict(step=step,self=stats,generated_event=event,bound_reached_before_step=seen_bound)
     if source_i is not None:
      s=source_stats[source_i];js=js_divergence(source_logits[source_i],logits);item.update(source_prefix=s,raw_source_self_js=js,source_target_event_index=rows[source_i]['source_target_event_index']);paired.append(dict(step=step,source=s,self=stats,raw_js=js,before_bound=not seen_bound))
      if step==0:assert js<1e-7
      sr=rows[source_i];source_i=links.get((sr['canonical_work'],sr['source_line'],sr['source_target_event_index']))
     steps_report.append(item);phase=advance(meter,phase,context[-1])
     if p['waits'][w]!='0':
      rest=dict(role='rest',pitch=None,written_duration_quarters=p['waits'][w]);context.append(rest);timing.append(vector(meter,phase));phase=advance(meter,phase,rest)
     context.append(token);timing.append(vector(meter,phase));context=context[-64:];timing=timing[-64:];seen_bound=seen_bound or token['pitch'] in (0,127)
    cases.append(dict(roster_index=k,onsets=trajectory_onsets(model['rollouts'][k]['events']),steps=steps_report))
  buckets=[]
  for low,high in [(0,1),(1,4),(4,8),(8,16),(16,32),(32,64),(64,96)]:
   selected=[x for x in paired if low<=x['step']<high];buckets.append(dict(step_start=low,step_end_exclusive=high,source=aggregate([x['source'] for x in selected]),self=aggregate([x['self'] for x in selected]),mean_raw_js=sum(x['raw_js'] for x in selected)/len(selected),before_bound_pairs=sum(x['before_bound'] for x in selected)))
  result=dict(seed=model['seed'],variant=model['variant'],weight_sha256=model['weight_sha256'],all_unique_source_prefixes=aggregate(list(source_stats.values())),all_self_prefixes=aggregate(self_stats),source_mode_interval_counts=dict(Counter(s['mode_interval'] for s in source_stats.values())),older_pitch_shuffle_top_choice_changed=sum(x['top_choice_changed'] for x in ablation)/len(ablation),older_pitch_shuffle_mean_raw_js=sum(x['raw_js'] for x in ablation)/len(ablation),paired_step_buckets=buckets,cases=cases);results.append(result);print(model['seed'],model['variant'],result['all_unique_source_prefixes'],result['all_self_prefixes'],flush=True)
 report=dict(status='FROZEN_SOURCE_SELF_PREFIX_DIAGNOSTIC_NOT_NEW_TRAINING',protocol=protocol,train_mode_interval=mode,train_mode_validation_accuracy=sum(v==mode for v in val_actual)/len(val_actual),validation_actual_negative_fraction=sum(v<0 for v in val_actual)/len(val_actual),validation_actual_zero_fraction=sum(v==0 for v in val_actual)/len(val_actual),validation_actual_positive_fraction=sum(v>0 for v in val_actual)/len(val_actual),results=results,optimizer_updates=0,installed=False,music_quality_verified=False,limitations=['Source-prefix statistics count unique targets; paired rollout paths overlap and are not independent works.','JS on unmasked neural pitch logits separates model-distribution changes from physical-bound masking, but is not a music-quality score.','Source and generated prefixes diverge; no original future is asserted to be the only correct continuation of a changed prefix.','Pitch shuffle creates counterfactual/OOD contexts for sensitivity only, not music labels or training examples.','Teacher prefixes have observed score placement resets; generated timing has no future source schedule, so divergence includes rhythm/meter and pitch effects.','No optimizer update, inference correction, sampling claim, installer or Studio change.'])
 save_report(report);print('COMPLETE trainmode',mode,'actual negative',report['validation_actual_negative_fraction'])
if __name__=='__main__':main()
