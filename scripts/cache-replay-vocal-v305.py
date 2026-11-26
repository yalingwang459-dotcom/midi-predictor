"""Observed-only features from OLD TRAIN groups only, never development replay."""
import contextlib,gzip,hashlib,importlib.util,io,json,sys
from pathlib import Path
import torch
from safetensors.torch import save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('views',ROOT/'scripts/cache-context-length-v303.py');views=importlib.util.module_from_spec(s);s.loader.exec_module(views)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 torch.set_num_threads(1);src=ROOT/'training/research-archives/notochord-v286/prospective-adaptation-rows.json.gz';rows=json.loads(gzip.decompress(src.read_bytes()));selected=[(i,r) for i,r in enumerate(rows) if r['split']=='train'];assert len(selected)==4774;train_groups={r['group'] for i,r in selected};dev_groups={r['group'] for r in rows if r['split']=='validation'};assert train_groups.isdisjoint(dev_groups)
 protocol=dict(date='2026-11-26',source_sha256=sha(src),row_ids=[i for i,r in selected],train_groups=sorted(train_groups),excluded_development_groups=sorted(dev_groups),lengths=[1,2,3,4,8,16],scope='Only v286TRAIN examples for replay. Source target labels unchanged; crop past only/rebase first retained onset. Fixedpiano+observedhistory IPVTfeatures, no futuretime/velocity. Fullsource repeatclass descriptive, not observed in shortviews or lossweight. Existing finite personalresearch admission, no final/commercial/Lakhclearance.',optimizer_updates=0);(ROOT/'training/reports/replay-vocal-v305-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');obj,_=views.loader.safe_checkpoint();source=views.loader.core_module();m=source.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval();del obj;features=torch.empty(len(selected)*6,512);records=[];pending=[]
 for pos,(rid,r) in enumerate(selected):
  for li,length in enumerate((1,2,3,4,8,16)):
   vi=6*pos+li;ev=views.context(r,length);records.append(dict(view=vi,row=rid,requested_length=length,observed_notes=len(ev)//2,split='train',group=r['group'],kind=r['kind'],target=r['events'][r['target_event_index']]['pitch'],previous=r['events'][r['target_event_index']-1]['pitch']));pending.append((vi,ev))
 pending.sort(key=lambda item:(len(item[1]),item[0]));checks={l:0 for l in (1,2,3,4,8,16)}
 with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
  for start in range(0,len(pending),32):
   batch=pending[start:start+32];hist=[[dict(inst=m.instrument_start_token,pitch=m.pitch_start_token,time=0.,vel=0)]+ev for vi,ev in batch];n=len(hist);length=max(map(len,hist));inst=torch.zeros(n,length,dtype=torch.long);pitch=inst.clone();t=torch.zeros(n,length);v=t.clone()
   for j,events in enumerate(hist):
    for k,e in enumerate(events):inst[j,k]=e['inst'];pitch[j,k]=e['pitch'];t[j,k]=e['time'];v[j,k]=e['vel']
   x=m.instrument_emb(inst)+m.pitch_emb(pitch)+m.time_emb(t)+m.vel_emb(v);initial=tuple(z.expand(m.rnn.num_layers,n,-1).contiguous() for z in m.initial_state);h,_=m.rnn(x,initial)
   for j,(vi,ev) in enumerate(batch):
    feature=(m.h_proj(h[j:j+1,len(hist[j])-1:len(hist[j])])+m.instrument_emb(torch.tensor([[1]]))).tanh().flatten();features[vi]=feature;requested=records[vi]['requested_length']
    if checks[requested]<4:
     m.reset()
     for event in ev:m.feed(**event)
     exact=(m.h_proj(m.h)+m.instrument_emb(torch.tensor([[1]]))).tanh().flatten();assert torch.allclose(feature,exact,rtol=1e-4,atol=1e-5);checks[requested]+=1
 fp=Path('/workspace/pretrained-model-cache/notochord-v282/v305-vocal-train-features.safetensors');save_file(dict(features=features,targets=torch.tensor([r['target'] for r in records]),row_ids=torch.tensor([r['row'] for r in records]),lengths=torch.tensor([r['requested_length'] for r in records])),str(fp));out=dict(complete=True,feature_sha256=sha(fp),train_source_rows=4774,views=len(records),native_checks=checks,groups_disjoint_from_old_development=True,records=records,scope=protocol['scope'],optimizer_updates=0,installed=False);(ROOT/'training/reports/replay-vocal-v305-features.json').write_text(json.dumps(out,indent=2)+'\n');print('TRAIN',len(records),checks,sha(fp))
if __name__=='__main__':main()
