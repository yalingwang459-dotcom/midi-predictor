"""Independent chronology scan and single-history native probability checks."""
import importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('audit',ROOT/'scripts/audit-context-clock-v313.py');a=importlib.util.module_from_spec(sp);sp.loader.exec_module(a);prev=a.prev

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);r=json.loads((ROOT/'training/reports/context-clock-v313-audit.json').read_text());p=json.loads((ROOT/'training/reports/context-clock-v313-protocol.json').read_text());assert prev.sha(ROOT/'scripts/audit-context-clock-v313.py')==p['implementation_sha256'];assert prev.sha(ROOT/'training/notochord_packed_context.py')==p['helper_sha256'];cases,_=prev.prior.cases_and_parent();cases={c['name']:c for c in cases};specs=a.model_specs();expected=[]
 for spec in specs:
  for record in spec['records']:
   pitches=[x['on']['pitch'] for x in record['pairs']];n=len(cases[record['name']]['events'])//2
   for kind,width in [('same4',4),('same8',8),('alternating8',8)]:
    end=None
    for start in range(len(pitches)-width+1):
     chunk=pitches[start:start+width];ok=len(set(chunk))==1 if kind!='alternating8' else len(set(chunk))==2 and chunk[::2]==[chunk[0]]*(width//2) and chunk[1::2]==[chunk[1]]*(width//2)
     if ok:end=start+width-1;break
    assert (end is not None)==record['flags'][kind]
    if end is not None:expected.append(dict(model=spec['label'],name=record['name'],suite=record['suite'],kind=kind,generated_note_number=end+1,history_notes_before_completing_pattern=n+end,within_training_max16=n+end<=16))
 assert expected==r['loop_chronology'];assert len(r['initial_clock_inventory'])==110
 for row in r['initial_clock_inventory']:assert row['first_onset_delta_seconds']==cases[row['name']]['events'][0]['time'] and row['input_notes']==len(cases[row['name']]['events'])//2
 obj,_=prev.prior.previous.prior.loader.safe_checkpoint();core=prev.prior.previous.prior.loader.core_module();checked=0;maximum=0.
 for spec in specs:
  state=dict(obj['model_state'])
  if spec['delta']:state.update(prev.load_file(spec['delta']['delta']))
  model=core.Notochord(**obj['kw']['model']);model.load_state_dict(state,strict=True);model.eval()
  with torch.inference_mode():
   for name in ('legacy-case10-stream17','short2-input9-stream17','Rieding-movement1-stream17'):
    record=next(x for x in spec['records'] if x['name']==name);comp=next(x for x in r['selected_frozen_history_comparisons'] if x['model']==spec['label'] and x['name']==name)
    for step in (0,8,23):
     raw=[dict(e) for e in cases[name]['events']]
     for pair in record['pairs'][:step]:raw.extend([dict(pair['on']),dict(pair['off'])])
     zero=[dict(e) for e in raw];zero[0]['time']=0.;window=[dict(e) for e in raw[-32:]];window[0]['time']=0.;probs=[]
     for history in (raw,zero,window):
      model.reset()
      for event in history:model.feed(**event)
      probs.append(a.native_logits(model)[:128].softmax(-1));checked+=1
     orig,z,w=probs;row=comp['steps'][step];last=raw[-2]['pitch'];values=dict(native_repeat_probability=float(orig[last]),fullzero_repeat_probability=float(z[last]),window_repeat_probability=float(w[last]),leading_clock_total_variation=float(.5*(orig-z).abs().sum()),truncation_total_variation=float(.5*(z-w).abs().sum()),distribution_total_variation=float(.5*(orig-w).abs().sum()))
     for key,value in values.items():err=abs(value-row[key]);maximum=max(maximum,err);assert err<1e-5
     assert int(orig.argmax())==row['native_top1'] and int(z.argmax())==row['fullzero_top1'] and int(w.argmax())==row['window_top1']
  assert all(torch.equal(value,state[name]) for name,value in model.named_parameters())
 out=dict(complete=True,optimizer_updates=0,new_sampled_notes=0,all_frozen_trajectories_chronology_independently_checked=550,native_context_reexecutions=checked,max_probability_or_TV_difference=maximum,all_parameter_values_unchanged=True,installed=False)
 (ROOT/'training/reports/context-clock-v313-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
