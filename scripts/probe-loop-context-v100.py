#!/usr/bin/env python3
"""Frozen long-same-note failure probes; no corrective labels or optimizer updates."""
import gzip,hashlib,importlib.util,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from safetensors.torch import load_file
from training.meter_written_attack import MeterWrittenModel
from training.relative_written_attack import representation_features,masked_heads
from training.observed_meter import advance,vector
from training.pitch_distribution_audit import describe,js_divergence,trajectory_onsets
ROOT=Path(__file__).resolve().parents[1]
def main():
 torch.set_num_threads(1);spec=importlib.util.spec_from_file_location('v99',ROOT/'scripts/continue-source-learning-v99.py');prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior);pilot=prior.load_pilot();base=pilot.load_base();path=ROOT/'training/reports/continued-learning-v99-training.json';r=json.loads(path.read_text());p=r['protocol'];raw=gzip.decompress((ROOT/'training/research-archives/spacing-events-v90/review-records.jsonl.gz').read_bytes());newraw=gzip.decompress((ROOT/'training/research-archives/division-sources-v96/review-records.jsonl.gz').read_bytes());assert hashlib.sha256(raw).hexdigest()==p['data_sha256'] and hashlib.sha256(newraw).hexdigest()==p['new_record_sha256'];rows=[json.loads(s) for s in raw.splitlines()+newraw.splitlines()];_,timings,states,hashes=pilot.prepare(rows,base);assert hashes==p['source_hashes'];lookup={(x['canonical_work'],x['source_line'],x['source_target_event_index']):i for i,x in enumerate(rows)};results=[]
 for model in r['results']:
  point=model['learning_curve'][-1];assert point['updates']==1024;file=ROOT/point['weight_path'];assert hashlib.sha256(file.read_bytes()).hexdigest()==point['weight_sha256'];m=MeterWrittenModel(len(p['durations']),len(p['waits']));m.load_state_dict(load_file(str(file)));m.eval();cases=[]
  with torch.no_grad():
   for case in point['rollouts']:
    start=trajectory_onsets(case['events'])['first_same24_window_start']
    if start is None:continue
    item=p['roster'][case['roster_index']];i=lookup[item['canonical_work'],item['source_line'],item['source_target_event_index']];context=list(rows[i]['observed']);time=list(timings[i]);meter=states[i]['meter'];phase=states[i]['phase_quarters'];probes=[]
    for step,event in enumerate(case['events']):
     if step in [start+1,start+16]:
      features=[a+b for a,b in zip(representation_features(context,'relative'),time)];x=torch.tensor([features]);a=torch.tensor([context[-1]['pitch']]);full=masked_heads(m,x,torch.tensor([len(features)]),a,'relative')[0][0];short=masked_heads(m,x[:,-8:],torch.tensor([min(8,len(features))]),a,'relative')[0][0];assert context[-1]['pitch']+int(full.argmax())-127==event['pitch'];older=[t['pitch'] for t in context[:-8] if t['pitch'] is not None];probes.append(dict(step=step,context_length=len(context),older_than8_pitch_values=len(older),older_than8_unique_pitches=len(set(older)),full=describe(full),last8_only=describe(short),js=js_divergence(full,short)))
     phase=advance(meter,phase,context[-1])
     if event['wait_quarters']!='0':
      rest=dict(role='rest',pitch=None,written_duration_quarters=event['wait_quarters']);context.append(rest);time.append(vector(meter,phase));phase=advance(meter,phase,rest)
     token={k:event[k] for k in ['role','pitch','written_duration_quarters']};context.append(token);time.append(vector(meter,phase));context=context[-64:];time=time[-64:]
     if step>=start+16:break
    cases.append(dict(roster_index=case['roster_index'],same24_start=start,probes=probes))
  results.append(dict(seed=model['seed'],weight_sha256=point['weight_sha256'],all_same24_cases=cases));print(model['seed'],'cases',len(cases),'zero modes',sum(x['full']['mode_interval']==0 for c in cases for x in c['probes']),'of',sum(len(c['probes']) for c in cases),flush=True)
 report=dict(status='FROZEN_REPEATED_NOTE_CONTEXT_PROBE_NOT_TRAINING',source_report_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),selection='All final1024same24failures in both seeds; probes at first repetition and sixteen steps into same-note window.',results=results,optimizer_updates=0,music_quality_verified=False,installed=False,limitations=['Last8truncation is an OOD context-sensitivity query, not a musical correctness label.','A same-note prefix is not universally wrong; this diagnoses long attractors in the user-rejected trajectories.','No sole causal claim about GRU memory, no correction, sampling or architecture benefit asserted.'])
 (ROOT/'training/reports/loop-context-v100-audit.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
