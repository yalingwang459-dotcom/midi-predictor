#!/usr/bin/env python3
"""Frozen read-only v121 drift trace + privileged source-timing intervention."""
import hashlib,importlib.util,json,sys
from pathlib import Path
from fractions import Fraction
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.register_written_attack import RegisterWrittenModel
from training.relative_written_attack import masked_heads
from training.adjacent_written_attack import adjacent_features
from training.observed_meter import vector,advance
from training.observed_pitch_intervention import scaffold_features
from training.attack_rollout_diagnostics import diagnose

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def module(n,p):
 s=importlib.util.spec_from_file_location(n,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def trace_native(m,row,timing,state,ds,ws,train_range):
 context=list(row['observed']);timing=list(timing);meter=state['meter'];phase=state['phase_quarters'];events=[];trace=[];initial=context[-1]['pitch'];m.eval()
 with torch.no_grad():
  for step in range(96):
   x=torch.tensor([[a+b+[0. if t['pitch'] is None else t['pitch']/127.] for a,b,t in zip(adjacent_features(context),timing,context)]]);anchor=context[-1]['pitch'];raw=m(x,torch.tensor([len(context)]));classes=torch.arange(255);valid=(anchor+classes-127>=0)&(anchor+classes-127<=127);z=raw[0][0];masked=z.masked_fill(~valid,-1e9);p=int(masked.argmax());rawmode=int(z.argmax());role,dur,wait=[int(h[0].argmax()) for h in raw[1:]]
   if not dur or not wait:raise ValueError('Unexpected unknown timing in archived full96')
   pitch=anchor+p-127;prob=masked.softmax(-1);delta=classes-127
   trace.append(dict(step=step+1,anchor=anchor,raw_pitch_class=rawmode,selected_pitch_class=p,physical_mask_changed_mode=rawmode!=p,physical_mask_removed_probability=float(z.softmax(-1)[~valid].sum()),selected_delta=p-127,expected_delta=float((prob*delta).sum()),pitch=pitch,outside_train_register=not train_range[0]<=pitch<=train_range[1],displacement_from_prefix=pitch-initial))
   phase=advance(meter,phase,context[-1]);token=dict(role='grace' if role else 'note',pitch=pitch,written_duration_quarters=ds[dur])
   if ws[wait]!='0':
    rest=dict(role='rest',pitch=None,written_duration_quarters=ws[wait]);context.append(rest);timing.append(vector(meter,phase));phase=advance(meter,phase,rest)
   context.append(token);timing.append(vector(meter,phase));context,timing=context[-64:],timing[-64:];events.append(dict(**token,wait_quarters=ws[wait]))
 first=next((i for i,e in enumerate(events) if e['pitch'] in (0,127)),None)
 return dict(events=events,steps=trace,first_boundary_step=None if first is None else first+1,first_outside_train_step=next((t['step'] for t in trace if t['outside_train_register']),None),pre_boundary_diagnostics=diagnose(events if first is None else events[:first]),diagnostics=diagnose(events))

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);training=ROOT/'training/reports/complete-expansion-v121-training.json';r=json.loads(training.read_text());assert r['complete'];p=r['protocol'];ds,ws=p['durations'],p['waits'];setup=module('setup122','scripts/train-complete-expansion-v121.py');tr,old,horn,_,new,*_=setup.setup();ids=old+horn+new;pitchvalues=[t['pitch'] for i in ids for t in tr[i]['observed']+[tr[i]['target']] if t['pitch'] is not None];bounds=[min(pitchvalues),max(pitchvalues)];del tr
 fresh=module('fresh122','scripts/evaluate-future-attacks-v113.py');rows,roster,views,timings,states=fresh.prepare();lookup={(row['source_line'],row['source_target_event_index']):i for i,row in enumerate(rows)};sourcechains=[]
 for a in roster:
  eligible=sorted((row['source_target_event_index'],i) for i,row in enumerate(rows) if row['source_line']==a['line'] and row['source_target_event_index']>=a['source_target_event_index']);assert len(eligible)>=32;sourcechains.append([i for _,i in eligible[:32]])
 protocol=dict(experiment='v122 read-only native drift traces and privileged true-source timing scaffold',training_report_sha256=sha(training),models=[dict(seed=a['seed'],variant=a['variant'],weight_path=a['weight_path'],weight_sha256=a['weight_sha256']) for a in r['results']],cases=30,seeds=[17,29],horizons=dict(native=96,source_timing_scaffold=32,source_fed=32),train_register_range=bounds,native='Exact archived greedy all-four-head96; trace unmasked/masked modes, mass removed by original physical MIDI mask, first departure from full TRAIN pitch range and first0/127. Diagnose only events strictly before first bound separately.',intervention='At each of32true source attacks, use the full observed source rhythm/roles/rests and observed meter state. Replace only previous generated source-indexed pitches; predict pitch argmax. No generated rhythm used. Privileged true future timing, NOT deployable inference, training data, repair, source retrieval or musicality approval.',source_fed='Unmodified true source contexts on same32positions; pointwise mode and source target recorded. Hypothetical predicted pitches not a free continuation.',source_chains=sourcechains,optimizer_updates=0,boismortier_op40_used=False,installed=False)
 pf=ROOT/'training/reports/register-drift-v122-protocol.json';assert not pf.exists() or json.loads(pf.read_text())==protocol;pf.write_text(json.dumps(protocol,indent=2)+'\n');out=[]
 for arm in r['results']:
  path=ROOT/arm['weight_path'];assert sha(path)==arm['weight_sha256'];m=RegisterWrittenModel(len(ds),len(ws));m.load_state_dict(load_file(str(path)));m.eval();cases=[]
  with torch.no_grad():
   for k,a in enumerate(roster):
    i=a['record_index'];native=trace_native(m,rows[i],timings[i],states[i],ds,ws,bounds);assert native['events']==arm['cases96'][k]['events'];generated={};scaffold=[];truth=[];pointwise=[]
    for j in sourcechains[k]:
     row=rows[j];v,anchor=scaffold_features(row,timings[j],generated);x=torch.tensor([v]);logits=masked_heads(m,x,torch.tensor([len(v)]),torch.tensor([anchor]),'relative')[0][0];pitch=anchor+int(logits.argmax())-127;generated[row['source_target_event_index']]=pitch;scaffold.append(dict(pitch=pitch,role=row['target']['role'],written_duration_quarters=row['target']['written_duration_quarters'],wait_quarters=str(sum(Fraction(t['written_duration_quarters']) for t in row['target_intervening_timing']))));truth.append(dict(row['target'],wait_quarters=scaffold[-1]['wait_quarters']));heads=masked_heads(m,torch.tensor([views[j]]),torch.tensor([len(views[j])]),torch.tensor([row['observed'][-1]['pitch']]),'relative');pointwise.append(row['observed'][-1]['pitch']+int(heads[0][0].argmax())-127)
    assert scaffold[0]['pitch']==native['events'][0]['pitch'];cases.append(dict(roster_index=k,work=a['work'],native=native,source_timing_scaffold=scaffold,scaffold_diagnostics=diagnose(scaffold),source_future=truth,source_future_diagnostics=diagnose(truth),source_fed_pointwise_modes=pointwise));
   item=dict(seed=arm['seed'],variant=arm['variant'],cases=cases);out.append(item);print('TRACED',arm['seed'],arm['variant'],flush=True)
  assert sha(path)==arm['weight_sha256']
 (ROOT/'training/reports/register-drift-v122-traces.json').write_text(json.dumps(dict(protocol_sha256=sha(pf),results=out,optimizer_updates=0,installed=False),indent=2)+'\n')
if __name__=='__main__':main()
