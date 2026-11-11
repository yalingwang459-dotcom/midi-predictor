#!/usr/bin/env python3
"""Independent source-scaffold reconstruction and cold native replay."""
import hashlib,importlib.util,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.register_written_attack import RegisterWrittenModel,rollout
from training.adjacent_written_attack import adjacent_features
from training.attack_rollout_diagnostics import diagnose
from training.grace_notation import encode_written_events
from training.observed_meter import advance,vector

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def module(n,p):
 s=importlib.util.spec_from_file_location(n,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def verify_conditionals(model,row,timing,state,events,steps,ds,ws):
 context=[dict(t) for t in row['observed']];timing=list(timing);meter=state['meter'];phase=state['phase_quarters'];inputs=[];maximum_batch_mean_delta_difference=0.
 for event in events:
  inputs.append([a+b+[0. if t['pitch'] is None else t['pitch']/127.] for a,b,t in zip(adjacent_features(context),timing,context)])
  phase=advance(meter,phase,context[-1])
  if event['wait_quarters']!='0':
   rest=dict(role='rest',pitch=None,written_duration_quarters=event['wait_quarters']);context.append(rest);timing.append(vector(meter,phase));phase=advance(meter,phase,rest)
  token={k:event[k] for k in ['role','pitch','written_duration_quarters']};context.append(token);timing.append(vector(meter,phase));context,timing=context[-64:],timing[-64:]
 # Batch evaluation is distinct from the original single-context tracing loop.
 for first in range(0,len(inputs),32):
  selected=inputs[first:first+32];lengths=torch.tensor([len(v) for v in selected]);x=torch.zeros(len(selected),int(max(lengths)),9)
  for j,v in enumerate(selected):x[j,:len(v)]=torch.tensor(v)
  heads=model(x,lengths)
  for j in range(len(selected)):
   step=steps[first+j];event=events[first+j];z=heads[0][j];classes=torch.arange(255);valid=(step['anchor']+classes-127>=0)&(step['anchor']+classes-127<=127);masked=z.masked_fill(~valid,-1e9)
   assert int(z.argmax())==step['raw_pitch_class'] and int(masked.argmax())==step['selected_pitch_class']
   single=model(x[j:j+1,:int(lengths[j])],lengths[j:j+1])[0][0];single_masked=single.masked_fill(~valid,-1e9)
   assert int(single.argmax())==int(z.argmax()) and int(single_masked.argmax())==int(masked.argmax())
   assert abs(float(single.softmax(-1)[~valid].sum())-step['physical_mask_removed_probability'])<1e-5
   assert abs(float((single_masked.softmax(-1)*(classes-127)).sum())-step['expected_delta'])<1e-5
   maximum_batch_mean_delta_difference=max(maximum_batch_mean_delta_difference,abs(float((masked.softmax(-1)*(classes-127)).sum())-step['expected_delta']))
   assert ('grace' if int(heads[1][j].argmax()) else 'note')==event['role']
   assert ds[int(heads[2][j].argmax())]==event['written_duration_quarters'] and ws[int(heads[3][j].argmax())]==event['wait_quarters']
 return len(inputs),maximum_batch_mean_delta_difference

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);pf=ROOT/'training/reports/register-drift-v122-protocol.json';p=json.loads(pf.read_text());file=ROOT/'training/reports/register-drift-v122-traces.json';r=json.loads(file.read_text());assert r['protocol_sha256']==sha(pf);train=ROOT/'training/reports/complete-expansion-v121-training.json';assert sha(train)==p['training_report_sha256'];prior=json.loads(train.read_text());fresh=module('fresh_verify122','scripts/evaluate-future-attacks-v113.py');rows,roster,views,timings,states=fresh.prepare();lines=json.loads((ROOT/'training/evaluation-reserved/fresh-melodies-v112/notation-lines.json').read_text())['lines'];ds,ws=prior['protocol']['durations'],prior['protocol']['waits'];cl=torch.arange(255);positions=0;native=0;conditionals=0;maximum_batch_mean_delta_difference=0.
 assert len(r['results'])==len(p['models'])==4 and len(roster)==len(p['source_chains'])==30
 for arm,weights in zip(r['results'],p['models']):
  assert len(arm['cases'])==30
  assert (arm['seed'],arm['variant'])==(weights['seed'],weights['variant']);path=ROOT/weights['weight_path'];assert sha(path)==weights['weight_sha256'];m=RegisterWrittenModel(len(ds),len(ws));m.load_state_dict(load_file(str(path)));m.eval()
  with torch.no_grad():
   for k,(case,info,chain) in enumerate(zip(arm['cases'],roster,p['source_chains'])):
    assert case['roster_index']==k and len(case['native']['events'])==96 and len(chain)==32
    original=next(a for a in prior['results'] if a['seed']==arm['seed'] and a['variant']==arm['variant']);assert case['native']['events']==original['cases96'][k]['events'];events=case['native']['events'];steps=case['native']['steps'];anchor=rows[info['record_index']]['observed'][-1]['pitch'];boundary=next((i for i,e in enumerate(events) if e['pitch'] in (0,127)),None);assert case['native']['first_boundary_step']==(None if boundary is None else boundary+1);assert diagnose(events[:boundary] if boundary is not None else events)==case['native']['pre_boundary_diagnostics']
    verified,batch_difference=verify_conditionals(m,rows[info['record_index']],timings[info['record_index']],states[info['record_index']],events,steps,ds,ws);conditionals+=verified;maximum_batch_mean_delta_difference=max(maximum_batch_mean_delta_difference,batch_difference)
    for t,e in zip(steps,events):
     assert t['anchor']==anchor and t['pitch']==e['pitch'] and t['selected_delta']==e['pitch']-anchor;assert t['physical_mask_changed_mode']==(t['raw_pitch_class']!=t['selected_pitch_class']);assert t['outside_train_register']==(not p['train_register_range'][0]<=e['pitch']<=p['train_register_range'][1]);anchor=e['pitch']
    if k in [0,10,20]:
     i=info['record_index'];cold=rollout(m,rows[i],timings[i],states[i],ds,ws,True,96);assert cold['events']==events;native+=1
    tokens,_=encode_written_events(lines[info['line']]['resolved_events'],include_silence=True);expected=[j for j in range(info['source_target_event_index'],len(tokens)) if tokens[j]['pitch'] is not None][:32];assert [rows[j]['source_target_event_index'] for j in chain]==expected
    generated={};replayed=[]
    for at,j in enumerate(chain):
     row=rows[j];previous=row['source_previous_event_index'];start=previous-len(row['observed'])+1;context=[dict(x) for x in row['observed']];assert all(i<=previous for i in generated)
     for offset,t in enumerate(context):
      if start+offset in generated:
       assert t['pitch'] is not None;t['pitch']=generated[start+offset]
     feature=[a+b+[0. if t['pitch'] is None else t['pitch']/127.] for a,b,t in zip(adjacent_features(context),timings[j],context)];anchor=context[-1]['pitch'];raw=m(torch.tensor([feature]),torch.tensor([len(context)]))[0][0];scores=raw.masked_fill((anchor+cl-127<0)|(anchor+cl-127>127),-1e9);pitch=anchor+int(scores.argmax())-127;assert pitch==case['source_timing_scaffold'][at]['pitch'];target=row['source_target_event_index'];assert target>previous;generated[target]=pitch;assert tokens[target]==row['target'];truth=case['source_future'][at];assert all(truth[key]==row['target'][key] for key in row['target']);positions+=1
     logits=m(torch.tensor([views[j]]),torch.tensor([len(views[j])]))[0][0];a=row['observed'][-1]['pitch'];logits=logits.masked_fill((a+cl-127<0)|(a+cl-127>127),-1e9);assert a+int(logits.argmax())-127==case['source_fed_pointwise_modes'][at]
    assert diagnose(case['source_timing_scaffold'])==case['scaffold_diagnostics'];assert diagnose(case['source_future'])==case['source_future_diagnostics']
  print('VERIFIED',arm['seed'],arm['variant'],flush=True)
 out=dict(all_checks_passed=True,traces_sha256=sha(file),protocol_sha256=sha(pf),independent_scaffold_pitch_modes=positions,independent_source_fed_modes=positions,cold_native96_replays=native,independent_native_conditional_distributions=conditionals,maximum_batch_mean_delta_difference=maximum_batch_mean_delta_difference,batch_and_single_argmax_identical=True,all120_native_traces_match_preserved_v121=True,optimizer_updates=0,installed=False)
 (ROOT/'training/reports/register-drift-v122-verification.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
