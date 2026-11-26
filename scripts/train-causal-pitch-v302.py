"""Matched gold-conditioned vs observed-only pitch-head adaptation, both native orders."""
import contextlib,hashlib,importlib.util,io,json,random,sys
from pathlib import Path
import torch,numpy as np
from safetensors.torch import load_file,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('study',ROOT/'scripts/train-instrument-corpus-v298.py');study=importlib.util.module_from_spec(s);s.loader.exec_module(study)
from training.studio_task_learning import flags

def load_data():
 cache=Path('/workspace/pretrained-model-cache/notochord-v282');data={'gold':{},'causal':{}}
 for domain,version in [('vocal',289),('instrumental',298)]:
  report=json.loads((ROOT/f'training/reports/notochord-v{version}-source-baseline.json').read_text());fp=cache/f'v{version}-source-features.safetensors';assert study.sha(fp)==report['features_sha256'];f=load_file(str(fp));ids=[i for i,r in enumerate(report['decisions']) if domain=='instrumental' or r['split']=='validation'];records=[report['decisions'][i] for i in ids];data['gold'][domain]=dict(features=f['features'][ids],targets=f['targets'][ids],records=records,source_feature_sha256=study.sha(fp))
  cr=json.loads((ROOT/f'training/reports/causal-pitch-v301-{domain}.json').read_text());cp=cache/f'v301-{domain}-features.safetensors';assert study.sha(cp)==cr['feature_sha256'];cf=load_file(str(cp));assert cf['row_ids'].tolist()==[r['row'] for r in records] and torch.equal(cf['targets'],data['gold'][domain]['targets']);data['causal'][domain]=dict(features=cf['features'],targets=cf['targets'],records=cr['records'],source_feature_sha256=study.sha(cp))
 return data

def evaluate(head,data):
 out={}
 with torch.inference_mode():
  for conditioning,domains in data.items():
   out[conditioning]={}
   for domain,d in domains.items():
    ids=[i for i,r in enumerate(d['records']) if domain=='vocal' or r['split']=='development_Rieding'];out[conditioning][domain]=study.summarize(head(d['features']).log_softmax(-1),d['targets'],d['records'],ids)
 return out

def main():
 torch.set_num_threads(1);cache=Path('/workspace/pretrained-model-cache/notochord-v282');data=load_data();pool=[i for i,r in enumerate(data['gold']['instrumental']['records']) if r['split']=='train_Torinesi'];assert len(pool)==4541;protocol=dict(date='2026-11-26',arms=['gold','causal'],seeds=[17,29],updates=200,batch_size=48,learning_rate=1e-4,sampler='Complete shuffled permutations, no tail dropping;9600draws=>all4541targets2or3times.',loss='Pitch CE only, original parent and fixed evalmode, AdamWdefaults/clip1. Only pitch projection changes.',design='Same source rows/targets/RNG draw order; only feature conditioning differs. Gold uses true future target time/velocity; causal fixed piano+observed history only. Both native orders vtip/ipvt run for EACHhead, parent bothorders, no rerolls/penalties/caps/seedselection.',source_feature_hashes={c:{d:v['source_feature_sha256'] for d,v in ds.items()} for c,ds in data.items()},train_row_ids=pool,development='Oldvocal1240andRieding527, wholeRieding excluded from adaptation. Causal source metrics primary; gold-conditioned metrics descriptive. Reused development and Lakh exposure limits unchanged.',acceptance='Both causal seeds improve exact causal source exits vs parent/control without losing genuine repeats/oldbackground/Rieding general pitch; raw native Same8/AB8notworse versus matched parent order. No automatic quality/Studio promotion.',operation_count=800,known_control_replication=400,new_causal_training_updates=400,installed=False)
 (ROOT/'training/reports/causal-pitch-v302-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');obj,_=study.loader.safe_checkpoint();source=study.loader.core_module();cases=json.loads((ROOT/'training/reports/instrument-corpus-v298-native-protocol.json').read_text());cons=source.EventConstraints(note_on_map={1:set(range(128))},note_off_map={1:set(range(128))},max_polyphony=1)
 def native(m):
  out={}
  with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
   for order in ('vtip','ipvt'):
    out[order]=[]
    for c in cases:
     m.reset()
     for e in c['events']:m.feed(**e)
     torch.manual_seed(c['seed']);np.random.seed(c['seed']);random.seed(c['seed']);pairs=[];error=None
     try:
      for _ in range(24):
       on=m.sample(cons=cons,order=order,predict_end=True).as_dict();m.feed(**on);off=m.sample(cons=cons,order=order,predict_end=True).as_dict();m.feed(**off);assert on['inst']==off['inst']==1 and on['pitch']==off['pitch'] and on['vel']>0 and off['vel']==0 and off['time']>0;pairs.append(dict(on=on,off=off))
     except Exception as ex:error=type(ex).__name__+': '+str(ex)
     out[order].append(dict(name=c['name'],pairs=pairs,error=error,flags=flags([p['on']['pitch'] for p in pairs])))
  return out
 m=source.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval();parent_source=evaluate(m.projection('p'),data);parent_native=native(m);del m;results=[]
 for arm in protocol['arms']:
  for seed in protocol['seeds']:
   torch.manual_seed(seed);random.seed(seed);np.random.seed(seed);m=source.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval()
   for p in m.parameters():p.requires_grad_(False)
   head=m.projection('p')
   for p in head.parameters():p.requires_grad_(True)
   opt=torch.optim.AdamW(head.parameters(),lr=1e-4);rng=random.Random(seed);order=[];cursor=0;epochs=0;draws=[];losses=[];d=data[arm]['instrumental']
   for step in range(200):
    ids=[]
    while len(ids)<48:
     if cursor==len(order):order=list(pool);rng.shuffle(order);cursor=0
     take=min(48-len(ids),len(order)-cursor);ids.extend(order[cursor:cursor+take]);cursor+=take
     if cursor==len(order):epochs+=1
    draws.append(ids);opt.zero_grad(set_to_none=True);loss=torch.nn.functional.cross_entropy(head(d['features'][ids]),d['targets'][ids]);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1);opt.step();losses.append(float(loss.detach()))
   assert epochs==2 and all(name.startswith('projections.1.') for name,p in m.named_parameters() if not torch.equal(p,obj['model_state'][name]));hp=cache/f'v302-{arm}-{seed}-head.safetensors';save_file({k:v.detach().contiguous() for k,v in head.state_dict().items()},str(hp));op=cache/f'v302-{arm}-{seed}-optimizer.pt';torch.save(dict(optimizer=opt.state_dict(),updates=200,sampler_rng=rng.getstate(),permutation_order=order,permutation_cursor=cursor,complete_epochs=epochs),op);metrics=evaluate(head,data);native_result=native(m);results.append(dict(arm=arm,seed=seed,head_sha256=study.sha(hp),optimizer_sha256=study.sha(op),losses=losses,row_draws=draws,source=metrics,native=native_result));print(arm,seed,json.dumps(metrics['causal']),flush=True)
 out=dict(complete=True,optimizer_operations=800,known_control_replication=400,new_causal_training_updates=400,parent_source=parent_source,parent_native=parent_native,results=results,installed=False,music_quality_verified=False,checkpoint_scope='External cache only, not Git-backed/commercially cleared')
 (ROOT/'training/reports/causal-pitch-v302-training.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
