"""All TRAIN repeat-prefix source fit, including continuations and exits; no updates."""
import importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('study',ROOT/'scripts/train-repeat-phase-v311.py');study=importlib.util.module_from_spec(sp);sp.loader.exec_module(study);prev=study.prev
from training.notochord_packed_context import pitch_logits

def main():
 sources,data,old,draws,obj,core,teachers=study.setup();pools={}
 for d,records in [('old',old['records']),('new',data['instrumental']['records'])]:
  for kind in ('repeat_continue','repeat_exit'):
   ids=[r['row'] for r in records if r['requested_length']==16 and r['kind']==kind and (d=='old' or r['split']=='train_Torinesi')];assert len(ids)==len(set(ids));pools[d+'/'+kind]=ids
 assert {k:len(v) for k,v in pools.items()}=={'old/repeat_continue':113,'old/repeat_exit':173,'new/repeat_continue':95,'new/repeat_exit':55}
 protocol=dict(optimizer_updates=0,scope='All436TRAIN repeat-prefix targets, context16 clipped to available observed prefix, native128 metrics; no development gradient or fresh holdout claim.',pools=pools,models=['parent','v309-retention17','v309-retention29','v311-phase17','v311-phase29'],implementation_sha256=prev.sha(Path(__file__)))
 pp=ROOT/'training/reports/repeat-phase-v311-trainfit-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 runs=[('parent',None)]
 for version,label in [('retention-v309','retention'),('repeat-phase-v311','phase')]:
  report=json.loads((ROOT/f'training/reports/{version}-training.json').read_text())
  for run in report['results']:runs.append((label+str(run['seed']),run['checkpoints'][-1]))
 results=[]
 for name,checkpoint in runs:
  state=dict(obj['model_state'])
  if checkpoint:
   assert prev.sha(Path(checkpoint['delta']))==checkpoint['delta_sha256'];state.update(prev.load_file(checkpoint['delta']))
  model=core.Notochord(**obj['kw']['model']);model.load_state_dict(state,strict=True);model.eval();metrics={}
  with torch.inference_mode():
   for key,ids in pools.items():
    d,kind=key.split('/');all_logits=[];targets=[];previous=[]
    for start in range(0,len(ids),64):
     chunk=ids[start:start+64];ev,on,_=sources.batch([(d,i,16) for i in chunk]);assert all(len(p:=[e['pitch'] for e in h if e['vel']>0])>=3 and p[-1]==p[-2]==p[-3] for h in ev);ps=[[e['pitch'] for e in h if e['vel']>0] for h in ev];assert all((e['pitch']==p[-1])==(kind=='repeat_continue') for p,e in zip(ps,on));all_logits.append(pitch_logits(model,ev)[:,:128]);targets.extend(e['pitch'] for e in on);previous.extend(p[-1] for p in ps)
    lp=torch.cat(all_logits).log_softmax(-1);target=torch.tensor(targets);pred=lp.argmax(-1);prevpitch=torch.tensor(previous);metrics[key]=dict(n=len(ids),correct=int((pred==target).sum()),mean_nll=float(-lp[torch.arange(len(ids)),target].mean()),mean_repeat_probability=float(lp.exp()[torch.arange(len(ids)),prevpitch].mean()),wrong_same_exit=int((pred==prevpitch).sum()) if kind=='repeat_exit' else None)
  results.append(dict(model=name,delta_sha256=checkpoint['delta_sha256'] if checkpoint else None,metrics=metrics));print('TRAINFIT',name,flush=True)
 out=dict(complete=True,optimizer_updates=0,protocol_sha256=prev.sha(pp),results=results,installed=False)
 (ROOT/'training/reports/repeat-phase-v311-trainfit.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
