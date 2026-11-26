"""Source/view alignment plus distributed native feature checks at every length."""
import contextlib,gzip,hashlib,importlib.util,io,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('loader',ROOT/'scripts/probe-notochord-load-v282.py');loader=importlib.util.module_from_spec(s);s.loader.exec_module(loader)
def main():
 torch.set_num_threads(1);cache=Path('/workspace/pretrained-model-cache/notochord-v282');obj,_=loader.safe_checkpoint();source=loader.core_module();m=source.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval();del obj;results=[]
 with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
  for domain in ('instrumental','vocal'):
   report=json.loads((ROOT/f'training/reports/context-length-v303-{domain}.json').read_text());protocol=json.loads((ROOT/f'training/reports/context-length-v303-{domain}-protocol.json').read_text());fp=cache/f'v303-{domain}-features.safetensors';assert hashlib.sha256(fp.read_bytes()).hexdigest()==report['feature_sha256'];f=load_file(str(fp));old=load_file(str(cache/f'v301-{domain}-features.safetensors'));assert torch.equal(f['features'][5::6],old['features']);src=ROOT/('training/research-archives/instrument-adaptation-v297/source-rows.json.gz' if domain=='instrumental' else 'training/research-archives/notochord-v286/prospective-adaptation-rows.json.gz');assert hashlib.sha256(src.read_bytes()).hexdigest()==protocol['source_sha256'];rows=json.loads(gzip.decompress(src.read_bytes()));views=report['records'];assert f['row_ids'].tolist()==[r['row'] for r in views] and f['lengths'].tolist()==[r['requested_length'] for r in views]
   for view in views:
    r=rows[view['row']];n=r['target_event_index']//2;assert view['observed_notes']==min(n,view['requested_length']);assert view['target']==int(f['targets'][view['view']])==r['events'][r['target_event_index']]['pitch'];assert view['previous']==r['events'][r['target_event_index']-1]['pitch'] and view['kind']==r['kind']
   sampled=[]
   for length in (1,2,3,4,8,16):
    eligible=[v for v in views if v['requested_length']==length];indices=sorted({0,len(eligible)//7,2*len(eligible)//7,3*len(eligible)//7,4*len(eligible)//7,5*len(eligible)//7,6*len(eligible)//7,len(eligible)-1})
    for j in indices:
     view=eligible[j];r=rows[view['row']];end=r['target_event_index'];start=end-2*view['observed_notes'];events=[dict(e) for e in r['events'][start:end]];events[0]['time']=0.;assert events[-1]['vel']==0 and events[0]['vel']>0 and len(events)==2*view['observed_notes'];m.reset()
     for e in events:m.feed(**e)
     feature=(m.h_proj(m.h)+m.instrument_emb(torch.tensor([[1]]))).tanh().flatten();diff=float((feature-f['features'][view['view']]).abs().max());assert torch.allclose(feature,f['features'][view['view']],rtol=1e-4,atol=1e-5);sampled.append(dict(view=view['view'],requested=length,actual=view['observed_notes'],maximum_difference=diff))
   results.append(dict(domain=domain,views_verified=len(views),length16_bitexact=True,native_distributed_checks=sampled))
 out=dict(complete=True,results=results,scope='Allview metadata/source labels verified, sampled distributed features checked by actual native feed; not independent reexecution of every feature vector.',optimizer_updates=0,installed=False)
 (ROOT/'training/reports/context-length-v303-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='results'},indent=2));print([(r['domain'],r['views_verified'],len(r['native_distributed_checks'])) for r in results])
if __name__=='__main__':main()
