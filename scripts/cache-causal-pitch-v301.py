"""Fixed-piano past-only native pitch features; no future target time/velocity."""
import contextlib,gzip,hashlib,importlib.util,io,json,sys
from pathlib import Path
import torch
from safetensors.torch import save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('loader',ROOT/'scripts/probe-notochord-load-v282.py');loader=importlib.util.module_from_spec(s);s.loader.exec_module(loader)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 torch.set_num_threads(1);domain=sys.argv[1];assert domain in ('instrumental','vocal');src=ROOT/('training/research-archives/instrument-adaptation-v297/source-rows.json.gz' if domain=='instrumental' else 'training/research-archives/notochord-v286/prospective-adaptation-rows.json.gz');rows=json.loads(gzip.decompress(src.read_bytes()));selected=[(i,r) for i,r in enumerate(rows) if domain=='instrumental' or r['split']=='validation'];protocol=dict(domain=domain,source_sha256=sha(src),selected_row_ids=[i for i,r in selected],scope='Causal native IPVT pitch: tanh(h_proj(observed h)+fixed piano instrument embedding1). Gold target pitch is label only; NO target time,velocity,other future event embeddings. Vocal development only, instrumental alltrain+development. Not final/Lakh-unseen holdout or complete music quality evaluation.',optimizer_updates=0);(ROOT/f'training/reports/causal-pitch-v301-{domain}-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');obj,_=loader.safe_checkpoint();source=loader.core_module();m=source.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval();del obj;features=[];records=[];checks=0
 with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
  for start in range(0,len(selected),32):
   batch=selected[start:start+32];hist=[[dict(inst=m.instrument_start_token,pitch=m.pitch_start_token,time=0.,vel=0)]+r['events'][:r['target_event_index']] for _,r in batch];n=len(batch);length=max(map(len,hist));inst=torch.zeros(n,length,dtype=torch.long);pitch=inst.clone();t=torch.zeros(n,length);v=t.clone()
   for j,events in enumerate(hist):
    for k,e in enumerate(events):inst[j,k]=e['inst'];pitch[j,k]=e['pitch'];t[j,k]=e['time'];v[j,k]=e['vel']
   x=m.instrument_emb(inst)+m.pitch_emb(pitch)+m.time_emb(t)+m.vel_emb(v);initial=tuple(z.expand(m.rnn.num_layers,n,-1).contiguous() for z in m.initial_state);h,_=m.rnn(x,initial)
   for j,(rid,r) in enumerate(batch):
    hidden=h[j:j+1,len(hist[j])-1:len(hist[j])];feature=(m.h_proj(hidden)+m.instrument_emb(torch.tensor([[1]]))).tanh().flatten();features.append(feature.clone());target=r['events'][r['target_event_index']]['pitch'];previous=r['events'][r['target_event_index']-1]['pitch'];records.append(dict(row=rid,split=r['domain'] if domain=='instrumental' else r['split'],kind=r['kind'],target=target,previous=previous));
    if checks<12:
     m.reset()
     for e in r['events'][:r['target_event_index']]:m.feed(**e)
     native=(m.h_proj(m.h)+m.instrument_emb(torch.tensor([[1]]))).tanh().flatten();assert torch.allclose(feature,native,rtol=1e-4,atol=1e-5);checks+=1
 fp=Path('/workspace/pretrained-model-cache/notochord-v282')/f'v301-{domain}-features.safetensors';save_file(dict(features=torch.stack(features),row_ids=torch.tensor([r['row'] for r in records]),targets=torch.tensor([r['target'] for r in records])),str(fp));out=dict(complete=True,domain=domain,feature_sha256=sha(fp),rows=len(records),native_prefix_checks=checks,records=records,scope=protocol['scope'],optimizer_updates=0,installed=False);(ROOT/f'training/reports/causal-pitch-v301-{domain}.json').write_text(json.dumps(out,indent=2)+'\n');print(domain,len(records),checks,sha(fp))
if __name__=='__main__':main()
