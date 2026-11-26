"""Native observed-only source views at requested lengths1/2/3/4/8/16."""
import contextlib,gzip,hashlib,importlib.util,io,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('loader',ROOT/'scripts/probe-notochord-load-v282.py');loader=importlib.util.module_from_spec(s);s.loader.exec_module(loader)
LENGTHS=(1,2,3,4,8,16)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def context(row,length):
 boundary=row['target_event_index'];assert boundary%2==0;known=boundary//2;take=min(length,known);events=[dict(e) for e in row['events'][boundary-2*take:boundary]];events[0]['time']=0.;return events

def main():
 torch.set_num_threads(1);domain=sys.argv[1];assert domain in ('instrumental','vocal');src=ROOT/('training/research-archives/instrument-adaptation-v297/source-rows.json.gz' if domain=='instrumental' else 'training/research-archives/notochord-v286/prospective-adaptation-rows.json.gz');rows=json.loads(gzip.decompress(src.read_bytes()));selected=[(i,r) for i,r in enumerate(rows) if domain=='instrumental' or r['split']=='validation'];cache=Path('/workspace/pretrained-model-cache/notochord-v282');oldp=cache/f'v301-{domain}-features.safetensors';oldr=json.loads((ROOT/f'training/reports/causal-pitch-v301-{domain}.json').read_text());assert sha(oldp)==oldr['feature_sha256'];old=load_file(str(oldp));assert old['row_ids'].tolist()==[i for i,r in selected]
 protocol=dict(date='2026-11-26',domain=domain,source_sha256=sha(src),lengths=LENGTHS,selected_row_ids=[i for i,r in selected],old_features_sha256=sha(oldp),policy='Same existing target rows and labels; requested observedhistory lengths1/2/3/4/8/16, capped by available past. Source targets/notes/timing unchanged. Crop only past context, rebase first retained onset to0; all later delta times retained, no cross-segment joining. Target event and future time/velocity excluded from features. Source repeat class remains descriptive FULLhistory label, may be unobservable in short views.',feature='tanh(h_proj(observedh)+fixedpianoembedding1), nativeIPVT. Length16 uses exact priorv301features for control parity.',optimizer_updates=0);(ROOT/f'training/reports/context-length-v303-{domain}-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');obj,_=loader.safe_checkpoint();source=loader.core_module();m=source.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval();del obj;features=torch.empty(len(selected)*6,512);records=[];pending=[]
 for pos,(rid,row) in enumerate(selected):
  for li,length in enumerate(LENGTHS):
   vi=pos*6+li;record=dict(view=vi,row=rid,requested_length=length,observed_notes=min(length,row['target_event_index']//2),split=row['domain'] if domain=='instrumental' else row['split'],kind=row['kind'],target=row['events'][row['target_event_index']]['pitch'],previous=row['events'][row['target_event_index']-1]['pitch']);records.append(record)
   if length==16:features[vi]=old['features'][pos]
   else:pending.append((vi,context(row,length)))
 previous_report=ROOT/f'training/reports/context-length-v303-{domain}.json';previous_json=json.loads(previous_report.read_text()) if previous_report.exists() else None;previous_feature_path=cache/f'v303-{domain}-features.safetensors'
 if previous_json and previous_json['views']==len(selected)*5:
  assert sha(previous_feature_path)==previous_json['feature_sha256'];previous_features=load_file(str(previous_feature_path));previous_lookup={(r['row'],r['requested_length']):r['view'] for r in previous_json['records']};remaining=[]
  for vi,ev in pending:
   key=(records[vi]['row'],records[vi]['requested_length'])
   if key in previous_lookup:features[vi]=previous_features['features'][previous_lookup[key]]
   else:remaining.append((vi,ev))
  pending=remaining
 checks=0
 with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
  for start in range(0,len(pending),32):
   batch=pending[start:start+32];hist=[[dict(inst=m.instrument_start_token,pitch=m.pitch_start_token,time=0.,vel=0)]+ev for vi,ev in batch];n=len(hist);length=max(map(len,hist));inst=torch.zeros(n,length,dtype=torch.long);pitch=inst.clone();t=torch.zeros(n,length);v=t.clone()
   for j,events in enumerate(hist):
    for k,e in enumerate(events):inst[j,k]=e['inst'];pitch[j,k]=e['pitch'];t[j,k]=e['time'];v[j,k]=e['vel']
   x=m.instrument_emb(inst)+m.pitch_emb(pitch)+m.time_emb(t)+m.vel_emb(v);initial=tuple(z.expand(m.rnn.num_layers,n,-1).contiguous() for z in m.initial_state);h,_=m.rnn(x,initial)
   for j,(vi,ev) in enumerate(batch):
    value=(m.h_proj(h[j:j+1,len(hist[j])-1:len(hist[j])])+m.instrument_emb(torch.tensor([[1]]))).tanh().flatten();features[vi]=value
    if checks<16:
     m.reset()
     for e in ev:m.feed(**e)
     exact=(m.h_proj(m.h)+m.instrument_emb(torch.tensor([[1]]))).tanh().flatten();assert torch.allclose(value,exact,rtol=1e-4,atol=1e-5);checks+=1
 assert torch.equal(features[5::6],old['features']);fp=cache/f'v303-{domain}-features.safetensors';save_file(dict(features=features,targets=torch.tensor([r['target'] for r in records]),row_ids=torch.tensor([r['row'] for r in records]),lengths=torch.tensor([r['requested_length'] for r in records])),str(fp));out=dict(complete=True,feature_sha256=sha(fp),source_rows=len(selected),views=len(records),native_short_context_checks=checks,length16_bitexact_to_v301=True,records=records,scope=protocol['policy'],optimizer_updates=0,installed=False);(ROOT/f'training/reports/context-length-v303-{domain}.json').write_text(json.dumps(out,indent=2)+'\n');print(domain,len(records),checks,sha(fp))
if __name__=='__main__':main()
