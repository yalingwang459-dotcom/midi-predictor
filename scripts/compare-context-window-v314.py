"""Input-context causal control, not a training result or output repair."""
import contextlib,importlib.util,io,json,random,sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('audit',ROOT/'scripts/audit-context-clock-v313.py');audit=importlib.util.module_from_spec(sp);sp.loader.exec_module(audit);prev=audit.prev
from training.studio_task_learning import flags

def generate(model,case,core,mode):
 history=[dict(e) for e in case['events']];history[0]['time']=0.;model.reset()
 for e in history:model.feed(**e)
 torch.manual_seed(case['seed']);np.random.seed(case['seed']);random.seed(case['seed']);pairs=[];contexts=[];cons=core.EventConstraints(note_on_map={1:set(range(128))},note_off_map={1:set(range(128))},max_polyphony=1)
 for step in range(24):
  if mode!='continuous_full_zero':
   selected=[dict(e) for e in (history[-32:] if mode=='window16_zero' else history)];selected[0]['time']=0.;model.reset()
   for e in selected:model.feed(**e)
  contexts.append(min(len(history)//2,16) if mode=='window16_zero' else len(history)//2)
  on=model.sample(cons=cons,order='ipvt',predict_end=True).as_dict();model.feed(**on);off=model.sample(cons=cons,order='ipvt',predict_end=True).as_dict();model.feed(**off);assert on['inst']==off['inst']==1 and on['pitch']==off['pitch'] and on['vel']>0 and off['vel']==0 and off['time']>0;pairs.append(dict(on=on,off=off));history.extend([dict(on),dict(off)])
 return dict(name=case['name'],suite=case['suite'],mode=mode,pairs=pairs,observed_context_notes=contexts,flags=flags([p['on']['pitch'] for p in pairs]))

def main():
 torch.use_deterministic_algorithms(True);torch.set_num_threads(1);cases,_=prev.prior.cases_and_parent();cases=[c for c in cases if c['name'] in audit.NAMES];assert len(cases)==8;specs=[s for s in audit.model_specs() if s['label'] in ('parent','retention17','phase29')];assert len(specs)==3;modes=['continuous_full_zero','reset_full_zero','window16_zero'];protocol=dict(date='2026-11-26',models=[dict(label=s['label'],delta_sha256=s['delta']['delta_sha256'] if s['delta'] else None) for s in specs],cases=cases,modes=modes,notes_per_trajectory=24,optimizer_updates=0,expected_new_note_pairs=3*8*3*24,control='Rebuildfullzerostartmustexactlymatchcontinuousfullzerostartall24pairs. Fororiginalleadingclock0,fullzeromustmatchfrozenbaselineall24. Windowmustmatchfulluntilhistoryexceeds16; RNGpreservedbyreplay.',design='Leadingclock0inallthreearms. Onlyvisiblehistorylengthchangesbetweenfullandwindow16. Sameweights/nativeIPVTall128pitches/maxpoly1/predict_end,sameseeds,nocap/reroll/penalty/forcedpitch. Windowisamodelinputintervention,notweights-onlyimprovement.',scope='Previouslyinspected8streams/3models,includingknownfailuresandcontrol. Conditionalposteriorcausaldiagnostic,notindependentmusicalityorfull110benchmarkacceptance. Nopromotion/Studiochange.',implementation_sha256=prev.sha(Path(__file__)),frozen_audit_sha256=prev.sha(ROOT/'training/reports/context-clock-v313-audit.json'))
 pp=ROOT/'training/reports/context-window-v314-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 obj,_=prev.prior.previous.prior.loader.safe_checkpoint();core=prev.prior.previous.prior.loader.core_module();records=[];baseline_pairs=0;reset_pairs=0;prefix_pairs=0
 with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
  for spec in specs:
   model=core.Notochord(**obj['kw']['model']);state=dict(obj['model_state'])
   if spec['delta']:
    cp=spec['delta'];assert prev.sha(Path(cp['delta']))==cp['delta_sha256'];state.update(prev.load_file(cp['delta']))
   model.load_state_dict(state,strict=True);model.eval()
   for case in cases:
    runs={mode:generate(model,case,core,mode) for mode in modes};full=runs[modes[0]];reset=runs[modes[1]];window=runs[modes[2]];assert full['pairs']==reset['pairs'];reset_pairs+=24
    if case['events'][0]['time']==0:
     old=next(r for r in spec['records'] if r['name']==case['name']);assert full['pairs']==old['pairs'];baseline_pairs+=24
    prefix=max(0,min(24,17-len(case['events'])//2));assert full['pairs'][:prefix]==window['pairs'][:prefix];prefix_pairs+=prefix
    records.extend(dict(model=spec['label'],**run) for run in runs.values())
   assert all(torch.equal(p,state[n]) for n,p in model.named_parameters())
   (ROOT/f"training/reports/context-window-v314-{spec['label']}.json").write_text(json.dumps([r for r in records if r['model']==spec['label']],indent=2)+'\n')
 summaries=[]
 for spec in specs:
  for mode in modes:
   rows=[r for r in records if r['model']==spec['label'] and r['mode']==mode];summaries.append(dict(model=spec['label'],mode=mode,n=len(rows),flags={k:sum(r['flags'][k] for r in rows) for k in ('same4','same8','alternating8')}))
 out=dict(complete=True,optimizer_updates=0,new_sampled_note_pairs=sum(len(r['pairs']) for r in records),full_reset_control_pairs_exact=reset_pairs,frozen_zero_clock_baseline_pairs_exact=baseline_pairs,window_pretruncation_pairs_exact=prefix_pairs,summaries=summaries,records=records,installed=False,musicality_verified=False,latency_certified=False)
 (ROOT/'training/reports/context-window-v314-comparison.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(summaries,indent=2))
if __name__=='__main__':main()
