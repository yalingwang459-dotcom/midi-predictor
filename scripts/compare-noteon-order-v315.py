"""Native IPVT versus IVPT: original parent, no weights or output repair."""
import contextlib,importlib.util,io,json,random,sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('prev',ROOT/'scripts/train-context-replay-v308.py');prev=importlib.util.module_from_spec(sp);sp.loader.exec_module(prev)
from training.studio_task_learning import flags

def generate(model,case,core,order):
 model.reset()
 for e in case['events']:model.feed(**e)
 torch.manual_seed(case['seed']);np.random.seed(case['seed']);random.seed(case['seed']);pairs=[];cons=core.EventConstraints(note_on_map={1:set(range(128))},note_off_map={1:set(range(128))},max_polyphony=1)
 for _ in range(24):
  on=model.sample(cons=cons,order=order,predict_end=True).as_dict();model.feed(**on);off=model.sample(cons=cons,order=order,predict_end=True).as_dict();model.feed(**off);assert on['inst']==off['inst']==1 and on['pitch']==off['pitch'] and on['vel']>0 and off['vel']==0 and off['time']>0;pairs.append(dict(on=on,off=off))
 return dict(name=case['name'],suite=case['suite'],order=order,pairs=pairs,flags=flags([p['on']['pitch'] for p in pairs]))

def main():
 torch.use_deterministic_algorithms(True);torch.set_num_threads(1);cases,parent=prev.prior.cases_and_parent();protocol=dict(date='2026-11-26',orders=['ipvt','ivpt'],cases=cases,notes_per_trajectory=24,optimizer_updates=0,models='Originalpinnedparentonly,notadaptedheadswhichweretrainedforIPVT',clock='Preservefrozenrawinitialdeltas,botharmsidentical. Continuousfullstate,nowindowintervention.',conditioning='IVPTpitch=observedh+fixedinst+independentlysampledpositivevelocity;no nexttime/no gold target. IPVTpitch=observedh+fixedinst. Positivity from same monophonic support, not pitch reranking.',scope='Order changesjointfactorizationandRNGassignment;notmatchedmusicaldraws,nottrainedweightsimprovement. Reused110cases,notfreshmusicality/latencyacceptance.',implementation_sha256=prev.sha(Path(__file__)))
 pp=ROOT/'training/reports/noteon-order-v315-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 obj,_=prev.prior.previous.prior.loader.safe_checkpoint();core=prev.prior.previous.prior.loader.core_module();model=core.Notochord(**obj['kw']['model']);model.load_state_dict(obj['model_state'],strict=True);model.eval();original=model._sample;order_now=[''];checks={'ipvt':0,'ivpt':0};maxerr=0.
 def checked(modality,ctx,event,cons):
  nonlocal maxerr
  if modality=='p':
   base=model.h_proj(model.h)+model.instrument_emb(torch.ones(1,1,dtype=torch.long));v=event.modality('v');assert event.modality('t') is None
   if order_now[0]=='ivpt':assert v is not None and v>0;base=base+model.vel_emb(torch.tensor([[float(v)]]))
   else:assert v is None
   diff=float((ctx-base).abs().max());assert diff<1e-6;maxerr=max(maxerr,diff);checks[order_now[0]]+=1
  return original(modality,ctx,event,cons)
 model._sample=checked;records=[];exact=0
 with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
  for order in protocol['orders']:
   order_now[0]=order
   for case in cases:
    row=generate(model,case,core,order)
    if order=='ipvt':assert row['pairs']==next(x for x in parent if x['name']==case['name'])['pairs'];exact+=24
    records.append(row)
   (ROOT/f'training/reports/noteon-order-v315-{order}.json').write_text(json.dumps([r for r in records if r['order']==order],indent=2)+'\n')
 assert checks==dict(ipvt=2640,ivpt=2640);assert all(torch.equal(p,obj['model_state'][n]) for n,p in model.named_parameters());summaries=[]
 for order in protocol['orders']:
  for suite in ('primary80','short30'):
   rows=[r for r in records if r['order']==order and r['suite']==suite];summaries.append(dict(order=order,suite=suite,n=len(rows),flags={k:sum(r['flags'][k] for r in rows) for k in ('same4','same8','alternating8')}))
 out=dict(complete=True,optimizer_updates=0,new_sampled_note_pairs=5280,ipvt_historical_pairs_exact=exact,causal_pitch_context_checks=checks,max_pitch_context_error=maxerr,summaries=summaries,records=records,parameters_unchanged=True,installed=False,musicality_verified=False)
 (ROOT/'training/reports/noteon-order-v315-comparison.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(summaries,indent=2))
if __name__=='__main__':main()
