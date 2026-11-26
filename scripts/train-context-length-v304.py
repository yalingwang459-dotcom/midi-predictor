"""Matched long-history versus balanced short-history adaptation, full native suite."""
import contextlib,gzip,hashlib,importlib.util,io,json,random,sys
from pathlib import Path
import numpy as np,torch
from safetensors.torch import load_file,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('prior',ROOT/'scripts/train-instrument-corpus-v298.py');prior=importlib.util.module_from_spec(s);s.loader.exec_module(prior)
from training.notochord_event_prefix import encode_event_prefix
from training.studio_task_learning import flags
LENGTHS=(1,2,3,4,8,16)
def load_data():
 cache=Path('/workspace/pretrained-model-cache/notochord-v282');data={}
 for domain in ('instrumental','vocal'):
  r=json.loads((ROOT/f'training/reports/context-length-v303-{domain}.json').read_text());fp=cache/f'v303-{domain}-features.safetensors';assert prior.sha(fp)==r['feature_sha256'];f=load_file(str(fp));assert f['row_ids'].tolist()==[d['row'] for d in r['records']];data[domain]=dict(features=f['features'],targets=f['targets'],records=r['records'],feature_sha256=prior.sha(fp))
 return data

def evaluate(head,data):
 out={}
 with torch.inference_mode():
  for domain,d in data.items():
   lp=head(d['features']).log_softmax(-1);pred=lp.argmax(-1);out[domain]={}
   for length in LENGTHS:
    eligible=[i for i,r in enumerate(d['records']) if r['requested_length']==length and (domain=='vocal' or r['split']=='development_Rieding')];bykind=[]
    for kind in ('background','repeat_continue','repeat_exit'):
     ids=[i for i in eligible if d['records'][i]['kind']==kind]
     if not ids:continue
     bykind.append(dict(kind=kind,n=len(ids),correct=int((pred[ids]==d['targets'][ids]).sum()),mean_nll=float(-lp[ids,d['targets'][ids]].mean()),wrong_same=sum(int(pred[i])==d['records'][i]['previous'] for i in ids) if kind=='repeat_exit' else None))
    out[domain][str(length)]=dict(n=len(eligible),correct=int((pred[eligible]==d['targets'][eligible]).sum()),mean_nll=float(-lp[eligible,d['targets'][eligible]].mean()),source_fullhistory_cohorts=bykind)
 return out

def cases_and_parent():
 p=json.loads((ROOT/'training/reports/notochord-v282-benchmark-protocol.json').read_text());old=json.loads(gzip.decompress((ROOT/'training/research-archives/notochord-v300/order-traces.json.gz').read_bytes()));cases=[];parent=[]
 for d in old:
  if d['order']!='ipvt':continue
  c=p['cases'][d['case']];name=f"legacy-case{d['case']}-stream{d['stream']}";cases.append(dict(name=name,seed=d['actual_seed'],events=encode_event_prefix(c['prefix'],len(c['prefix'])-1,80)['events'],domain=d['domain']));parent.append(dict(name=name,pairs=d['pairs'],error=d['error'],flags=d['flags']))
 extra=json.loads((ROOT/'training/reports/instrument-corpus-v298-native-protocol.json').read_text());pr=json.loads((ROOT/'training/reports/causal-pitch-v302-training.json').read_text())['parent_native']['ipvt']
 for c in extra:
  if not c['name'].startswith('Rieding'):continue
  cases.append(dict(**c,domain='development_Rieding'));d=next(x for x in pr if x['name']==c['name']);parent.append(d)
 assert len(cases)==len(parent)==80
 return cases,parent

def main():
 torch.set_num_threads(1);cache=Path('/workspace/pretrained-model-cache/notochord-v282');data=load_data();inst=data['instrumental'];long_ids=[i for i,r in enumerate(inst['records']) if r['requested_length']==16 and r['split']=='train_Torinesi'];assert len(long_ids)==4541;pool=[inst['records'][i]['row'] for i in long_ids];lookup={(r['row'],r['requested_length']):i for i,r in enumerate(inst['records'])};cases,parent_native=cases_and_parent();protocol=dict(date='2026-11-26',arms=['long_control','mixed_history'],seeds=[17,29],updates=200,batch_size=48,learning_rate=1e-4,train_row_ids=pool,lengths=LENGTHS,source_feature_hashes={k:v['feature_sha256'] for k,v in data.items()},sampling='Same source row permutation schedule, tails cross epochs,9600queries=>every4541position2or3times. Control requested16; treatment balanced independent shuffled six-length blocks, eachrequestedlength1600queries; actual length capped by available source past. Same labels, no note invention or new source targets.',length_rng='PythonRandom(seed+304000), independent of source row RNG; no repeat-class/validation conditioning.',training='Originalparent, pitchprojectiononly, observed-only fixedpiano features/nativeIPVT, CE,AdamWdefaults,clip1,evalmode. Gold futuretime/velocity absent.400controloperationsreplicatev302causal+400newmixedhistoryupdates; no bestseed or checkpoint selection.',evaluation='All5views ofoldvocaldevelopment1240andRieding527;80fixedIPVTnativecases:fullv30076+4Rieding,24acceptedpairs each. Fullsource repeat labels not necessarily observable atlength1/2, so short-view cohorts descriptive only.',acceptance='Both mixed seeds must improve length1/2 sourcepitch vsparent/control, preserve length16 genuine repeats/exits/background, rawSame8/AB8notworse. No automatic musicality/latency/Studio promotion; developmentreuse/Lakh/source-licensinglimitsunchanged.',operation_count=800,new_mixed_updates=400,installed=False)
 (ROOT/'training/reports/context-length-v304-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');(ROOT/'training/reports/context-length-v304-native-protocol.json').write_text(json.dumps(cases,indent=2)+'\n');obj,_=prior.loader.safe_checkpoint();source=prior.loader.core_module();m=source.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval();parent_source=evaluate(m.projection('p'),data);del m;cons=source.EventConstraints(note_on_map={1:set(range(128))},note_off_map={1:set(range(128))},max_polyphony=1);results=[]
 for arm in protocol['arms']:
  for seed in protocol['seeds']:
   torch.manual_seed(seed);np.random.seed(seed);random.seed(seed);m=source.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval()
   for p in m.parameters():p.requires_grad_(False)
   head=m.projection('p')
   for p in head.parameters():p.requires_grad_(True)
   opt=torch.optim.AdamW(head.parameters(),lr=1e-4);rng=random.Random(seed);length_rng=random.Random(seed+304000);order=[];cursor=0;epochs=0;length_order=[];length_cursor=0;draws=[];length_draws=[];losses=[]
   for step in range(200):
    ids=[]
    while len(ids)<48:
     if cursor==len(order):order=list(pool);rng.shuffle(order);cursor=0
     take=min(48-len(ids),len(order)-cursor);ids.extend(order[cursor:cursor+take]);cursor+=take
     if cursor==len(order):epochs+=1
    ls=[]
    for _ in ids:
     if arm=='long_control':ls.append(16)
     else:
      if length_cursor==len(length_order):length_order=list(LENGTHS);length_rng.shuffle(length_order);length_cursor=0
      ls.append(length_order[length_cursor]);length_cursor+=1
    views=[lookup[i,l] for i,l in zip(ids,ls)];draws.append(ids);length_draws.append(ls);opt.zero_grad(set_to_none=True);loss=torch.nn.functional.cross_entropy(head(inst['features'][views]),inst['targets'][views]);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1);opt.step();losses.append(float(loss.detach()))
   assert epochs==2;assert all(n.startswith('projections.1.') for n,p in m.named_parameters() if not torch.equal(p,obj['model_state'][n]));hp=cache/f'v304-{arm}-{seed}-head.safetensors';save_file({k:v.detach().contiguous() for k,v in head.state_dict().items()},str(hp));op=cache/f'v304-{arm}-{seed}-optimizer.pt';torch.save(dict(optimizer=opt.state_dict(),updates=200,sampler_rng=rng.getstate(),order=order,cursor=cursor,epochs=epochs,length_rng=length_rng.getstate(),length_order=length_order,length_cursor=length_cursor),op);metrics=evaluate(head,data);native=[]
   with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
    for c in cases:
     m.reset()
     for e in c['events']:m.feed(**e)
     torch.manual_seed(c['seed']);np.random.seed(c['seed']);random.seed(c['seed']);pairs=[];error=None
     try:
      for _ in range(24):
       on=m.sample(cons=cons,order='ipvt',predict_end=True).as_dict();m.feed(**on);off=m.sample(cons=cons,order='ipvt',predict_end=True).as_dict();m.feed(**off);assert on['inst']==off['inst']==1 and on['pitch']==off['pitch'] and on['vel']>0 and off['vel']==0 and off['time']>0;pairs.append(dict(on=on,off=off))
     except Exception as ex:error=type(ex).__name__+': '+str(ex)
     native.append(dict(name=c['name'],pairs=pairs,error=error,flags=flags([p['on']['pitch'] for p in pairs])))
   results.append(dict(arm=arm,seed=seed,head_sha256=prior.sha(hp),optimizer_sha256=prior.sha(op),losses=losses,row_draws=draws,length_draws=length_draws,source=metrics,native=native));print(arm,seed,'Same8',sum(d['flags']['same8'] for d in native),'AB8',sum(d['flags']['alternating8'] for d in native),flush=True)
 out=dict(complete=True,optimizer_operations=800,known_control_updates=400,new_mixed_updates=400,parent_source=parent_source,parent_native=parent_native,results=results,checkpoint_scope='Externalcacheonly,notGit-backed/commerciallycleared',installed=False,music_quality_verified=False)
 (ROOT/'training/reports/context-length-v304-training.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
