"""TRAIN-only whole-prefix/target transposition; preserve rhythm and source split."""
import importlib.util,json,sys
from pathlib import Path
import torch
from safetensors.torch import save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('m',ROOT/'scripts/train-rehearsal-v320.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);prev=m.prev
from training.notochord_noteon_task import cue_features
SHIFTS=[-5,-3,-1,0,1,3,5];CACHE=Path('/workspace/pretrained-model-cache/notochord-v282/v321')

def main():
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True);sources,data,old,obj,core,datasets,lookups,pools=m.setup();items=[]
 for domain in ('old','new'):
  for kind in ('repeat_exit','repeat_continue'):
   for row in pools[domain][kind]:
    ev,on,off=sources.batch([(domain,row,16)])
    for shift in SHIFTS:
     assert all(0<=e['pitch']+shift<128 for e in ev[0]+[on[0],off[0]])
     items.append(dict(domain=domain,row=row,kind=kind,shift=shift,target=on[0]['pitch']+shift))
 assert len(items)==436*7;protocol=dict(date='2026-11-26',optimizer_updates=0,shifts=SHIFTS,items=items,design='OnlyTRAINrepeatedprefixrehearsalpositions;allpaston/offpitchesandtargettransposeidentically. Time/velocity/intervalsunchanged;noDEV/Riedingadmission, no newworks. Shift0paritywithv316cuefeatures.',source_feature_sha256=prev.sha(ROOT/'training/reports/noteon-task-v316-features.json'),implementation_sha256=prev.sha(Path(__file__)),helper_sha256=prev.sha(ROOT/'training/notochord_noteon_task.py'))
 pp=ROOT/'training/reports/transposition-v321-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 CACHE.mkdir(exist_ok=True);model=core.Notochord(**obj['kw']['model']);model.load_state_dict(obj['model_state'],strict=True);model.eval();vectors=[];maxdiff=0.;checks=0
 with torch.inference_mode():
  for start in range(0,len(items),128):
   batch=items[start:start+128];histories=[]
   for item in batch:
    ev,on,off=sources.batch([(item['domain'],item['row'],16)]);history=[dict(e,pitch=e['pitch']+item['shift']) for e in ev[0]]
    assert [e['time'] for e in history]==[e['time'] for e in ev[0]] and [e['vel'] for e in history]==[e['vel'] for e in ev[0]]
    assert [b['pitch']-a['pitch'] for a,b in zip(history,history[1:])]==[b['pitch']-a['pitch'] for a,b in zip(ev[0],ev[0][1:])];histories.append(history)
   x,_=cue_features(model,histories);vectors.append(x.clone())
   for i,item in enumerate(batch):
    if item['shift']==0:
     original=datasets[item['domain']]['features'][lookups[item['domain']][item['row'],16]];diff=float((x[i]-original).abs().max());maxdiff=max(maxdiff,diff);assert diff<2e-5;checks+=1
 path=CACHE/'features.safetensors';save_file(dict(features=torch.cat(vectors),targets=torch.tensor([i['target'] for i in items])),str(path));out=dict(complete=True,optimizer_updates=0,source_positions=436,derived_views=3052,shift0_checks=checks,max_shift0_feature_error=maxdiff,feature_file=str(path),feature_sha256=prev.sha(path),protocol_sha256=prev.sha(pp),all_time_velocity_and_intervals_preserved=True,new_independent_pieces=0)
 (ROOT/'training/reports/transposition-v321-features.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
