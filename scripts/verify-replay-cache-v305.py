"""Check replay TRAIN exclusion and distributed native past-only features."""
import contextlib,gzip,hashlib,importlib.util,io,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('loader',ROOT/'scripts/probe-notochord-load-v282.py');loader=importlib.util.module_from_spec(s);s.loader.exec_module(loader)
def main():
 torch.set_num_threads(1);r=json.loads((ROOT/'training/reports/replay-vocal-v305-features.json').read_text());p=json.loads((ROOT/'training/reports/replay-vocal-v305-protocol.json').read_text());src=ROOT/'training/research-archives/notochord-v286/prospective-adaptation-rows.json.gz';assert hashlib.sha256(src.read_bytes()).hexdigest()==p['source_sha256'];rows=json.loads(gzip.decompress(src.read_bytes()));fp=Path('/workspace/pretrained-model-cache/notochord-v282/v305-vocal-train-features.safetensors');assert hashlib.sha256(fp.read_bytes()).hexdigest()==r['feature_sha256'];f=load_file(str(fp));assert f['row_ids'].tolist()==[d['row'] for d in r['records']];assert len(r['records'])==28644;dev={i for i,x in enumerate(rows) if x['split']=='validation'};train={i for i,x in enumerate(rows) if x['split']=='train'};assert set(f['row_ids'].tolist())==train and train.isdisjoint(dev);assert {rows[i]['group'] for i in train}.isdisjoint({rows[i]['group'] for i in dev})
 for d in r['records']:
  row=rows[d['row']];assert row['split']==d['split']=='train' and row['group']==d['group'];assert d['target']==int(f['targets'][d['view']])==row['events'][row['target_event_index']]['pitch'];assert d['observed_notes']==min(d['requested_length'],row['target_event_index']//2)
 obj,_=loader.safe_checkpoint();core=loader.core_module();m=core.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval();del obj;sampled=[]
 with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
  for length in (1,2,3,4,8,16):
   selected=[d for d in r['records'] if d['requested_length']==length]
   for j in sorted({0,len(selected)//7,2*len(selected)//7,3*len(selected)//7,4*len(selected)//7,5*len(selected)//7,6*len(selected)//7,len(selected)-1}):
    d=selected[j];row=rows[d['row']];end=row['target_event_index'];events=[dict(e) for e in row['events'][end-2*d['observed_notes']:end]];events[0]['time']=0.;m.reset()
    for e in events:m.feed(**e)
    actual=(m.h_proj(m.h)+m.instrument_emb(torch.tensor([[1]]))).tanh().flatten();diff=float((actual-f['features'][d['view']]).abs().max());assert torch.allclose(actual,f['features'][d['view']],rtol=1e-4,atol=1e-5);sampled.append(dict(view=d['view'],requested=length,actual=d['observed_notes'],max_difference=diff))
 out=dict(complete=True,train_rows_verified=4774,source_views_verified=28644,development_rows_and_groups_excluded=True,native_distributed_checks=sampled,scope='48distributedfeatureschecked, not independent recomputationofall28644vectors. TRAIN-only replay/personalscope;nooptimizerupdates.',optimizer_updates=0,installed=False)
 (ROOT/'training/reports/replay-vocal-v305-verification.json').write_text(json.dumps(out,indent=2)+'\n');print('Verified',len(r['records']),'TRAIN views and',len(sampled),'native feature checks')
if __name__=='__main__':main()
