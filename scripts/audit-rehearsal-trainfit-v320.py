"""TRAIN-only fit of matched known-NoteOn parent and v317 heads; zero updates."""
import importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('s',ROOT/'scripts/train-noteon-task-v317.py');s=importlib.util.module_from_spec(sp);sp.loader.exec_module(s);prev=s.prev

def main():
 sources,data,old,draws,obj,core=s.load();r=json.loads((ROOT/'training/reports/rehearsal-v320-training.json').read_text());protocol=dict(optimizer_updates=0,models=['parent','uniform17','uniform29','repeat_rehearsal17','repeat_rehearsal29'],lengths=[1,2,16],scope='All9315TRAINpositionsatthreeobservedlengths;fullsourceclassdescriptiveatshortlengths;no developmentfit/selection/newpredictor.',feature_report_sha256=prev.sha(ROOT/'training/reports/noteon-task-v316-features.json'),training_report_sha256=prev.sha(ROOT/'training/reports/rehearsal-v320-training.json'),implementation_sha256=prev.sha(Path(__file__)))
 pp=ROOT/'training/reports/rehearsal-v320-trainfit-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 runs=[('parent',None)]+[(x['arm']+str(x['seed']),x['checkpoints'][-1]) for x in r['results']];results=[]
 with torch.inference_mode():
  for label,cp in runs:
   model=core.Notochord(**obj['kw']['model']);state=dict(obj['model_state'])
   if cp:assert prev.sha(Path(cp['delta']))==cp['delta_sha256'];state.update(prev.load_file(cp['delta']))
   model.load_state_dict(state,strict=True);model.eval();metrics={}
   for domain,d in [('old',old),('new',data['instrumental'])]:
    metrics[domain]={}
    for length in protocol['lengths']:
     ids=[i for i,v in enumerate(d['records']) if v['requested_length']==length and (domain=='old' or v['split']=='train_Torinesi')];logits=model.projection('p')(d['features'][ids])[:,:128];target=d['targets'][ids];records=[d['records'][i] for i in ids];metrics[domain][str(length)]=prev.summarize_queries(logits,target,records,None)
   results.append(dict(model=label,metrics=metrics))
 out=dict(complete=True,optimizer_updates=0,development_positions_used=0,results=results,scope='TRAINfitdiagnostic,notmusicalityorheldoutacceptance.')
 (ROOT/'training/reports/rehearsal-v320-trainfit-audit.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
