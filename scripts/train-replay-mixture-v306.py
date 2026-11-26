"""Fixed common-new slots; compare extra new data against old TRAIN replay."""
import contextlib,hashlib,importlib.util,io,json,random,sys
from pathlib import Path
import numpy as np,torch
from safetensors.torch import load_file,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('previous',ROOT/'scripts/train-context-length-v304.py');previous=importlib.util.module_from_spec(s);s.loader.exec_module(previous)
from training.studio_task_learning import flags
LENGTHS=[1,2,3,4,8,16]
class Stream:
 def __init__(self,pool,seed):self.pool=list(pool);self.rng=random.Random(seed);self.order=[];self.cursor=0;self.epochs=0
 def draw(self,n):
  result=[]
  while len(result)<n:
   if self.cursor==len(self.order):self.order=list(self.pool);self.rng.shuffle(self.order);self.cursor=0
   k=min(n-len(result),len(self.order)-self.cursor);result.extend(self.order[self.cursor:self.cursor+k]);self.cursor+=k
   if self.cursor==len(self.order):self.epochs+=1
  return result
 def state(self):return dict(pool=self.pool,order=self.order,cursor=self.cursor,epochs=self.epochs,rng=self.rng.getstate())
def load_all():
 data=previous.load_data();cache=Path('/workspace/pretrained-model-cache/notochord-v282');report=json.loads((ROOT/'training/reports/replay-vocal-v305-features.json').read_text());fp=cache/'v305-vocal-train-features.safetensors';assert previous.prior.sha(fp)==report['feature_sha256'];f=load_file(str(fp));assert f['row_ids'].tolist()==[r['row'] for r in report['records']];old=dict(features=f['features'],targets=f['targets'],records=report['records'],feature_sha256=previous.prior.sha(fp));assert all(r['split']=='train' for r in old['records']);return data,old

def cases_and_parent():
 cases=json.loads((ROOT/'training/reports/context-length-v304-native-protocol.json').read_text());p=json.loads((ROOT/'training/reports/context-length-v304-training.json').read_text())['parent_native'];sp=json.loads((ROOT/'training/reports/context-length-v304-short-protocol.json').read_text())['cases'];sr=json.loads((ROOT/'training/reports/context-length-v304-short-native.json').read_text())['results'][0]['records'];out=[dict(c,suite='primary80') for c in cases]
 for c in sp:out.append(dict(name=c['name'],seed=c['actual_seed'],events=c['events'],suite='short30'))
 parent=[dict(d,suite='primary80') for d in p]+[dict(d,suite='short30') for d in sr];assert len(out)==len(parent)==110;return out,parent

def main():
 torch.set_num_threads(1);cache=Path('/workspace/pretrained-model-cache/notochord-v282');data,old=load_all();new=data['instrumental'];npool=[r['row'] for r in new['records'] if r['requested_length']==16 and r['split']=='train_Torinesi'];opool=[r['row'] for r in old['records'] if r['requested_length']==16];assert len(npool)==4541 and len(opool)==4774;nlookup={(r['row'],r['requested_length']):i for i,r in enumerate(new['records'])};olookup={(r['row'],r['requested_length']):i for i,r in enumerate(old['records'])};cases,parent_native=cases_and_parent();protocol=dict(date='2026-11-26',arms=['new_only','old_replay'],seeds=[17,29],updates=200,batch_size=48,learning_rate=1e-4,common_new_slots=24,other_slots=24,train_new_ids=npool,train_old_ids=opool,features=dict(new=new['feature_sha256'],old_train=old['feature_sha256'],development={k:v['feature_sha256'] for k,v in data.items()}),design='Same original parent, causal fixedpiano IPVT features, pitch projection only,CE,AdamWdefaults,clip1,evalmode. First24new source IDs/lengths match botharms eachstep. Other24extra-new control vsold TRAIN treatment. Same total9600queries/updatebudget; treatment hashalfnewexposure, intentionalreplaytradeoff. No development/Rieding replay, auxiliarygate,KL,cap,reroll or repair.',streams='Commonnew seed;extra_new seed+306000;old seed+306100. Lengthcommon seed+306200,lengthother seed+306201;shuffledpermutationstreams,24slots divisible6 =>4queries/requestedlength perdomain slot andbatch.',lengths=LENGTHS,acceptance='Bothreplayseedsretain/improveolddevelopment1/2and16sourceexit/continuation/backgroundvsparent/control;RiedinggeneralpredictionandrawSame8/AB8notregress.110fixednativecasesanalyzedasprimary80/short30separately. No automatic musicality/Studio promotion; allsources/reuseddevelopment/Lakh/personalscope limits unchanged.',operation_count=800,installed=False)
 (ROOT/'training/reports/replay-mixture-v306-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');(ROOT/'training/reports/replay-mixture-v306-native-protocol.json').write_text(json.dumps(cases,indent=2)+'\n');obj,_=previous.prior.loader.safe_checkpoint();source=previous.prior.loader.core_module();m=source.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval();parent_source=previous.evaluate(m.projection('p'),data);del m;cons=source.EventConstraints(note_on_map={1:set(range(128))},note_off_map={1:set(range(128))},max_polyphony=1);results=[]
 for arm in protocol['arms']:
  for seed in protocol['seeds']:
   torch.manual_seed(seed);random.seed(seed);np.random.seed(seed);m=source.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval()
   for p in m.parameters():p.requires_grad_(False)
   head=m.projection('p')
   for p in head.parameters():p.requires_grad_(True)
   opt=torch.optim.AdamW(head.parameters(),lr=1e-4);common=Stream(npool,seed);extra=Stream(npool,seed+306000);replay=Stream(opool,seed+306100);lc=Stream(LENGTHS,seed+306200);le=Stream(LENGTHS,seed+306201);losses=[];draws=[]
   for step in range(200):
    ns=common.draw(24);others=(extra if arm=='new_only' else replay).draw(24);lens=lc.draw(24);lens_other=le.draw(24);nx=[nlookup[r,l] for r,l in zip(ns,lens)];ox=[(nlookup if arm=='new_only' else olookup)[r,l] for r,l in zip(others,lens_other)];second=new if arm=='new_only' else old;features=torch.cat([new['features'][nx],second['features'][ox]]);targets=torch.cat([new['targets'][nx],second['targets'][ox]]);draws.append(dict(common_new=ns,other=others,length_common=lens,length_other=lens_other));opt.zero_grad(set_to_none=True);loss=torch.nn.functional.cross_entropy(head(features),targets);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1);opt.step();losses.append(float(loss.detach()))
   assert all(n.startswith('projections.1.') for n,p in m.named_parameters() if not torch.equal(p,obj['model_state'][n]));hp=cache/f'v306-{arm}-{seed}-head.safetensors';save_file({k:v.detach().contiguous() for k,v in head.state_dict().items()},str(hp));op=cache/f'v306-{arm}-{seed}-optimizer.pt';torch.save(dict(optimizer=opt.state_dict(),updates=200,common=common.state(),extra=extra.state(),replay=replay.state(),length_common=lc.state(),length_other=le.state()),op);metrics=previous.evaluate(head,data);native=[]
   with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
    for c in cases:
     m.reset()
     for e in c['events']:m.feed(**e)
     torch.manual_seed(c['seed']);np.random.seed(c['seed']);random.seed(c['seed']);pairs=[];error=None
     try:
      for _ in range(24):
       on=m.sample(cons=cons,order='ipvt',predict_end=True).as_dict();m.feed(**on);off=m.sample(cons=cons,order='ipvt',predict_end=True).as_dict();m.feed(**off);assert on['inst']==off['inst']==1 and on['pitch']==off['pitch'] and on['vel']>0 and off['vel']==0 and off['time']>0;pairs.append(dict(on=on,off=off))
     except Exception as ex:error=type(ex).__name__+': '+str(ex)
     native.append(dict(name=c['name'],suite=c['suite'],pairs=pairs,error=error,flags=flags([p['on']['pitch'] for p in pairs])))
   results.append(dict(arm=arm,seed=seed,head_sha256=previous.prior.sha(hp),optimizer_sha256=previous.prior.sha(op),losses=losses,row_draws=draws,source=metrics,native=native));print(arm,seed,[(suite,sum(d['flags']['same8'] for d in native if d['suite']==suite),sum(d['flags']['alternating8'] for d in native if d['suite']==suite)) for suite in ('primary80','short30')],flush=True)
 out=dict(complete=True,optimizer_operations=800,parent_source=parent_source,parent_native=parent_native,results=results,checkpoint_scope='External cache only, not Git-backed/commerciallycleared',installed=False,music_quality_verified=False)
 (ROOT/'training/reports/replay-mixture-v306-training.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
