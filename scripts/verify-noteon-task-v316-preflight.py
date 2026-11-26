"""Check every cue label/past velocity plus actual native conditioning before training."""
import copy,importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('study',ROOT/'scripts/train-noteon-task-v316.py');s=importlib.util.module_from_spec(sp);sp.loader.exec_module(s);prev=s.prev
from training.notochord_packed_context import observed_events
from training.notochord_noteon_task import cue_features,generate

def main():
 sources,data,old,draws,obj,core=s.load();datasets={**data,'old_train':old};total=0
 for name,d in datasets.items():
  for i,r in enumerate(d['records']):
   row=sources.rows['new' if name=='instrumental' else 'old'][r['row']];on=row['events'][row['target_event_index']];past=row['events'][row['target_event_index']-2];assert int(d['targets'][i])==on['pitch'] and float(d['past_velocities'][i])==past['vel'];total+=1
 model=core.Notochord(**obj['kw']['model']);model.load_state_dict(obj['model_state'],strict=True);model.eval();checks=0;maximum=0.
 with torch.inference_mode():
  for name,d in datasets.items():
   for i in [(j*(len(d['records'])-1))//15 for j in range(16)]:
    r=d['records'][i];row=sources.rows['new' if name=='instrumental' else 'old'][r['row']];a=observed_events(row,r['requested_length']);changed=copy.deepcopy(row);changed['events'][changed['target_event_index']].update(pitch=(row['events'][row['target_event_index']]['pitch']+13)%128,time=99.,vel=1);b=observed_events(changed,r['requested_length']);assert a==b;x,_=cue_features(model,[a]);y,_=cue_features(model,[b]);assert torch.equal(x,y);diff=float((x[0]-d['features'][i]).abs().max());maximum=max(maximum,diff);assert diff<2e-5;checks+=1
  original=model._sample;ctxchecks=[0];maxctx=[0.]
  def checked(modality,ctx,event,cons):
   if modality=='p':
    assert event.modality('v') is not None and event.modality('v')>0 and event.modality('t') is None
    expected=model.h_proj(model.h)+model.instrument_emb(torch.ones(1,1,dtype=torch.long))+model.vel_emb(torch.tensor([[float(event.modality('v'))]]));err=float((expected-ctx).abs().max());assert err<1e-6;maxctx[0]=max(maxctx[0],err);ctxchecks[0]+=1
   return original(modality,ctx,event,cons)
  model._sample=checked;torch.set_num_threads(1);cases,_=prev.prior.cases_and_parent();selected=[c for c in cases if c['name'] in ('legacy-case10-stream17','Rieding-movement1-stream17')];assert len(selected)==2
  for case in selected:generate(model,case,core)
  assert all(torch.equal(p,obj['model_state'][n]) for n,p in model.named_parameters())
 out=dict(complete=True,optimizer_updates=0,all_feature_targets_and_past_velocity_labels_checked=total,live_cue_feature_and_future_perturbation_checks=checks,max_feature_difference=maximum,actual_native_cue_pitch_context_checks=ctxchecks[0],max_native_pitch_context_error=maxctx[0],discarded_smoke_sample_pairs=48,all_parameters_unchanged=True)
 (ROOT/'training/reports/noteon-task-v316-preflight.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
