"""Frozen conditional source-pitch baseline; no sampled future or optimizer updates."""
import contextlib,gzip,hashlib,importlib.util,io,json,math,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
s=importlib.util.spec_from_file_location('loader',ROOT/'scripts/probe-notochord-load-v282.py');loader=importlib.util.module_from_spec(s);s.loader.exec_module(loader)

def main():
 torch.set_num_threads(1);path=ROOT/'training/research-archives/notochord-v286/prospective-adaptation-rows.json.gz';rows=json.loads(gzip.decompress(path.read_bytes()));selected=[(i,r) for i,r in enumerate(rows) if r['kind']!='background']
 for split in ('train','validation'):
  pool=[(i,r) for i,r in enumerate(rows) if r['kind']=='background' and r['split']==split];pool.sort(key=lambda x:hashlib.sha256(f"v287:{x[1]['group']}:{x[1]['line']}:{x[1]['target']}".encode()).hexdigest());selected.extend(pool[:64])
 selected.sort();protocol=dict(rows_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),row_ids=[i for i,r in selected],selection='All411 repeat rows plus64 background per split selected by fixed hash before outputs.',metric='Source pitch conditional on GOLD target velocity/time and piano, 128-pitch softmax; not raw native generation, no next-note prediction accuracy or music-quality certification.',optimizer_updates=0)
 (ROOT/'training/reports/notochord-v287-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
 obj,_=loader.safe_checkpoint();source=loader.core_module();m=source.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);del obj;m.eval();records=[];verified=0;features=[]
 with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
  for begin in range(0,len(selected),32):
   batch=selected[begin:begin+32];hist=[]
   for _,r in batch:hist.append([dict(inst=m.instrument_start_token,pitch=m.pitch_start_token,time=0.,vel=0)]+r['events'][:r['target_event_index']])
   n=len(hist);length=max(map(len,hist));inst=torch.zeros(n,length,dtype=torch.long);pitch=inst.clone();times=torch.zeros(n,length);vel=times.clone()
   for j,events in enumerate(hist):
    for k,e in enumerate(events):inst[j,k]=e['inst'];pitch[j,k]=e['pitch'];times[j,k]=e['time'];vel[j,k]=e['vel']
   x=m.instrument_emb(inst)+m.pitch_emb(pitch)+m.time_emb(times)+m.vel_emb(vel);initial=tuple(t.expand(m.rnn.num_layers,n,-1).contiguous() for t in m.initial_state);h,_=m.rnn(x,initial)
   for j,(rid,r) in enumerate(batch):
    hidden=h[j:j+1,len(hist[j])-1:len(hist[j])];gold=r['events'][r['target_event_index']];ctx=m.h_proj(hidden)+m.vel_emb(torch.tensor([[float(gold['vel'])]]))+m.time_emb(torch.tensor([[gold['time']]]))+m.instrument_emb(torch.tensor([[gold['inst']]]));features.append(ctx.tanh().detach().flatten().clone());logits=m.projection('p')(ctx.tanh()).flatten();lp=logits.log_softmax(-1);p=lp.exp();prev=r['events'][r['target_event_index']-1]['pitch'];target=gold['pitch'];pred=int(logits.argmax())
    if verified<12:
     m.reset()
     for event in r['events'][:r['target_event_index']]:m.feed(**event)
     assert torch.allclose(m.h,hidden,rtol=1e-4,atol=1e-5),'batch/native context mismatch';native=m.h_proj(m.h)+m.vel_emb(torch.tensor([[float(gold['vel'])]]))+m.time_emb(torch.tensor([[gold['time']]]))+m.instrument_emb(torch.tensor([[gold['inst']]]));single=m.projection('p')(native.tanh()).flatten().log_softmax(-1);assert torch.allclose(single,lp,rtol=1e-4,atol=1e-5);verified+=1
    records.append(dict(row=rid,split=r['split'],kind=r['kind'],previous=prev,target=target,predicted=pred,target_nll=float(-lp[target]),target_probability=float(p[target]),repeat_probability=float(p[prev]),correct=pred==target,wrong_same_exit=r['kind']=='repeat_exit' and pred==prev))
 summaries=[]
 for split in ('train','validation'):
  for kind in ('repeat_continue','repeat_exit','background'):
   ds=[d for d in records if d['split']==split and d['kind']==kind];summaries.append(dict(split=split,kind=kind,count=len(ds),conditional_top1=sum(d['correct'] for d in ds)/len(ds),mean_target_nll=sum(d['target_nll'] for d in ds)/len(ds),mean_repeat_probability=sum(d['repeat_probability'] for d in ds)/len(ds),wrong_same_exits=sum(d['wrong_same_exit'] for d in ds)))
 from safetensors.torch import save_file
 cache=Path('/workspace/pretrained-model-cache/notochord-v282/v287-source-features.safetensors');save_file(dict(features=torch.stack(features),row_ids=torch.tensor([d['row'] for d in records]),targets=torch.tensor([d['target'] for d in records])),str(cache))
 out=dict(features_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),complete=True,rows=len(records),native_vs_batch_checks=verified,summaries=summaries,scope=protocol['metric'],validation_scope='Prospective adaptation-only; reused vocal sources and unknown Notochord pretraining overlap.',optimizer_updates=0,installed=False,decisions=records)
 (ROOT/'training/reports/notochord-v287-source-baseline.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='decisions'},indent=2))
if __name__=='__main__':main()
