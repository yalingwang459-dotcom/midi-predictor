"""Finite matched head-only vs recurrent+head contextual source adaptation."""
import contextlib,gzip,hashlib,importlib.util,io,json,random,sys,time
from pathlib import Path
import torch,numpy as np
from safetensors.torch import load_file,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('loader',ROOT/'scripts/probe-notochord-load-v282.py');loader=importlib.util.module_from_spec(s);s.loader.exec_module(loader)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def logits_for(m,rows):
 histories=[[dict(inst=m.instrument_start_token,pitch=m.pitch_start_token,time=0.,vel=0)]+r['events'][:r['target_event_index']] for r in rows];n=len(rows);length=max(map(len,histories));inst=torch.zeros(n,length,dtype=torch.long);pitch=inst.clone();times=torch.zeros(n,length);vel=times.clone()
 for j,events in enumerate(histories):
  for k,e in enumerate(events):inst[j,k]=e['inst'];pitch[j,k]=e['pitch'];times[j,k]=e['time'];vel[j,k]=e['vel']
 x=m.instrument_emb(inst)+m.pitch_emb(pitch)+m.time_emb(times)+m.vel_emb(vel);initial=tuple(t.expand(m.rnn.num_layers,n,-1).contiguous() for t in m.initial_state);h,_=m.rnn(x,initial);last=h[torch.arange(n),torch.tensor([len(e)-1 for e in histories])][:,None,:];g=[r['events'][r['target_event_index']] for r in rows];ctx=m.h_proj(last)+m.vel_emb(torch.tensor([[float(e['vel'])] for e in g]))+m.time_emb(torch.tensor([[e['time']] for e in g]))+m.instrument_emb(torch.tensor([[e['inst']] for e in g]));return m.projection('p')(ctx.tanh())[:,0,:]
def evaluate(m,rows,ids):
 outputs=[]
 with torch.no_grad():
  for start in range(0,len(ids),32):
   batch=ids[start:start+32];lp=logits_for(m,[rows[i] for i in batch]).log_softmax(-1)
   for j,i in enumerate(batch):
    r=rows[i];target=r['source_target_pitch'];prev=r['events'][r['target_event_index']-1]['pitch'];pred=int(lp[j].argmax());outputs.append(dict(row=i,kind=r['kind'],target=target,previous=prev,predicted=pred,nll=float(-lp[j,target])))
 return outputs

def main():
 torch.set_num_threads(1);cache=Path('/workspace/pretrained-model-cache/notochord-v282');path=ROOT/'training/research-archives/notochord-v286/prospective-adaptation-rows.json.gz';rows=json.loads(gzip.decompress(path.read_bytes()));base=json.loads((ROOT/'training/reports/notochord-v287-protocol.json').read_text());validation=[i for i in base['row_ids'] if rows[i]['split']=='validation'];pools={k:[i for i,r in enumerate(rows) if r['split']=='train' and r['kind']==k] for k in ('repeat_continue','repeat_exit','background')};protocol=dict(seeds=[17,29],arms=['head_only','context_and_head'],updates_per_run=32,batch_size=8,draws_per_update=dict(repeat_continue=2,repeat_exit=2,background=4),learning_rate=1e-5,optimizer='AdamW defaults, clip1, model.eval',source_sha256=sha(path),validation_row_ids=validation,train_row_ids=pools,design='Same original parent and exact draw schedule; only trainable context factor differs. CE conditional on gold target time/velocity, causal recurrent prefix excludes target. Control pitch projection only; treatment GRU recurrent parameters plus pitch projection. Embeddings, h_proj, initial states and other output heads frozen. Changes in recurrent state can alter rhythm behavior despite frozen rhythm parameters.',acceptance='No automatic promotion; require both seeds improve exact validation exits vs control and parent, retain genuine repeats and background, and raw same/alternating loops not worsen. Validation reused developmental vocal sources, not independent final or musicality certification.',checkpoint_scope='External cache only, not Git-backed/commercially cleared',installed=False)
 (ROOT/'training/reports/notochord-v292-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');obj,_=loader.safe_checkpoint();source=loader.core_module();results=[];parent_metrics=None
 for arm in protocol['arms']:
  for seed in protocol['seeds']:
   torch.manual_seed(seed);random.seed(seed);np.random.seed(seed);m=source.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval()
   for name,param in m.named_parameters():param.requires_grad_(name.startswith('projections.1.') or (arm=='context_and_head' and name.startswith('rnn.')))
   if parent_metrics is None:parent_metrics=evaluate(m,rows,validation)
   trainable=[p for p in m.parameters() if p.requires_grad];opt=torch.optim.AdamW(trainable,lr=1e-5);rng=random.Random(seed);losses=[];draws=[];start=time.perf_counter()
   for step in range(32):
    ids=[]
    for kind,count in protocol['draws_per_update'].items():ids.extend(rng.choices(pools[kind],k=count))
    draws.append(ids);opt.zero_grad(set_to_none=True);logits=logits_for(m,[rows[i] for i in ids]);target=torch.tensor([rows[i]['source_target_pitch'] for i in ids]);loss=torch.nn.functional.cross_entropy(logits,target);loss.backward();torch.nn.utils.clip_grad_norm_(trainable,1);opt.step();losses.append(float(loss.detach()));print('UPDATE',arm,seed,step+1,flush=True) if (step+1)%8==0 else None
   changed=[k for k,v in m.state_dict().items() if not torch.equal(v,obj['model_state'][k])];assert changed and all(k.startswith('projections.1.') or (arm=='context_and_head' and k.startswith('rnn.')) for k in changed);assert arm!='context_and_head' or any(k.startswith('rnn.') for k in changed)
   cp=cache/f'v292-{arm}-{seed}.safetensors';save_file({k:m.state_dict()[k].detach().contiguous() for k in changed},str(cp));op=cache/f'v292-{arm}-{seed}-optimizer.pt';torch.save(dict(optimizer=opt.state_dict(),updates=32,sampler_rng=rng.getstate(),torch_rng=torch.get_rng_state()),op);evaluation=evaluate(m,rows,validation)
   traces=json.loads(gzip.decompress((ROOT/'training/research-archives/notochord-v282/traces.json.gz').read_bytes()));cases=json.loads((ROOT/'training/reports/notochord-v282-benchmark-protocol.json').read_text())['cases'];cons=source.EventConstraints(note_on_map={1:set(range(128))},note_off_map={1:set(range(128))},max_polyphony=1);native=[]
   from training.notochord_event_prefix import encode_event_prefix
   from training.studio_task_learning import flags
   with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
    for d in traces:
     if d['case'] not in (10,12):continue
     m.reset()
     for e in encode_event_prefix(cases[d['case']]['prefix'],len(cases[d['case']]['prefix'])-1,80)['events']:m.feed(**e)
     torch.manual_seed(d['actual_sampling_seed']);np.random.seed(d['actual_sampling_seed']);random.seed(d['actual_sampling_seed']);pairs=[];error=None
     try:
      for _ in range(24):
       on=m.sample(cons=cons,order='vtip',predict_end=True).as_dict();m.feed(**on);off=m.sample(cons=cons,order='vtip',predict_end=True).as_dict();m.feed(**off);assert on['pitch']==off['pitch'] and on['vel']>0 and off['vel']==0 and off['time']>0;pairs.append(dict(on=on,off=off))
     except Exception as ex:error=type(ex).__name__+': '+str(ex)
     native.append(dict(case=d['case'],stream=d['base_sampling_seed'],pairs=pairs,error=error,flags=flags([p['on']['pitch'] for p in pairs])))
   results.append(dict(arm=arm,seed=seed,updates=32,trainable_parameters=sum(p.numel() for p in trainable),changed_keys=changed,checkpoint_sha256=sha(cp),optimizer_sha256=sha(op),losses=losses,row_draws=draws,validation=evaluation,native=native,seconds=time.perf_counter()-start))
 out=dict(complete=True,optimizer_updates=128,parent_validation=parent_metrics,results=results,installed=False,music_quality_verified=False,checkpoint_backup='External cache only, not Git-backed')
 (ROOT/'training/reports/notochord-v292-context.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
