"""Build frozen causal known-NoteOn input features, no optimization."""
import importlib.util,json,sys
from pathlib import Path
import torch
from safetensors.torch import save_file,load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('base',ROOT/'scripts/train-retention-v309.py');base=importlib.util.module_from_spec(sp);sp.loader.exec_module(base);prev=base.prev
from training.notochord_noteon_task import cue_features
CACHE=Path('/workspace/pretrained-model-cache/notochord-v282/v316')
def main():
 CACHE.mkdir(exist_ok=True);sources,data,old,draws,obj,core,teachers=base.setup();protocol=dict(date='2026-11-26',optimizer_updates=0,task='NextNoteOn,piano1,velocitycopiedfromlastobservedonset. No gold nextvelocity/time in pitchinput;firstobservedonset0;length1/2/3/4/8/16.',cache_names=['instrumental','vocal','old_train'],helper_sha256=prev.sha(ROOT/'training/notochord_noteon_task.py'),implementation_sha256=prev.sha(Path(__file__)),original_feature_sha256={**{k:v['feature_sha256'] for k,v in data.items()},'old_train':old['feature_sha256']},sources_sha256={k:prev.sha(p) for k,p in sources.paths.items()},scope='Frozenoriginalparentencoder,onlynewpitchtaskconditioning. TRAINanddevelopmentseparate;nocorpusaugmentation/optimization/Studiochange.')
 pp=ROOT/'training/reports/noteon-task-v316-feature-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 model=core.Notochord(**obj['kw']['model']);model.load_state_dict(obj['model_state'],strict=True);model.eval();datasets={**data,'old_train':old};reports={};maximum=0.;checks=0
 with torch.inference_mode():
  for name,d in datasets.items():
   path=CACHE/(name+'-features.safetensors');meta=CACHE/(name+'-features.json')
   if meta.exists():
    info=json.loads(meta.read_text());assert info['protocol_sha256']==prev.sha(pp) and info['feature_sha256']==prev.sha(path);reports[name]=info;continue
   all_features=[];past_vel=[];diff=0.
   for start in range(0,len(d['records']),128):
    records=d['records'][start:start+128];specs=[('new' if name=='instrumental' else 'old',r['row'],r['requested_length']) for r in records];ev,_,_=sources.batch(specs);new,raw=cue_features(model,ev);error=float((raw-d['features'][start:start+len(records)]).abs().max());assert error<2e-5;diff=max(diff,error);all_features.append(new.clone());past_vel.extend(float(h[-2]['vel']) for h in ev)
   tensors=dict(features=torch.cat(all_features),targets=d['targets'],row_ids=torch.tensor([r['row'] for r in d['records']]),lengths=torch.tensor([r['requested_length'] for r in d['records']]),past_velocities=torch.tensor(past_vel));temp=Path(str(path)+'.tmp');save_file(tensors,str(temp));temp.replace(path)
   # Distributed native checks: fixed output velocity autosets before pitch.
   checked=[(i*(len(d['records'])-1))//15 for i in range(16)]
   for i in checked:
    r=d['records'][i];ev,_,_=sources.batch([('new' if name=='instrumental' else 'old',r['row'],r['requested_length'])]);model.reset()
    for event in ev[0]:model.feed(**event)
    x=(model.h_proj(model.h)+model.instrument_emb(torch.ones(1,1,dtype=torch.long))+model.vel_emb(torch.tensor([[past_vel[i]]]))).tanh().reshape(-1);assert float((x-tensors['features'][i]).abs().max())<2e-5;checks+=1
   info=dict(n=len(d['records']),file=str(path),feature_sha256=prev.sha(path),protocol_sha256=prev.sha(pp),raw_feature_parity_max=diff,native_views_checked=16,velocity_values=sorted(set(past_vel)),records_unchanged=True);meta.write_text(json.dumps(info,indent=2)+'\n');reports[name]=info;maximum=max(maximum,diff);print('CACHED',name,info['n'],flush=True)
 out=dict(complete=True,optimizer_updates=0,datasets=reports,task_helper_sha256=protocol['helper_sha256'],input_protocol_sha256=prev.sha(pp),scope='Cueusesknownpastvelocity,nofuturelabel.No deployment or commercial/musicality clearance.')
 (ROOT/'training/reports/noteon-task-v316-features.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
