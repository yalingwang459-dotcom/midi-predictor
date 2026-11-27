"""Read-only exact next-pitch TRAIN fit on actual repeat-prefix source views, not music acceptance."""
import collections,gzip,hashlib,importlib.util,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('trial372',ROOT/'scripts/train-repeat-coverage-v372.py');n=importlib.util.module_from_spec(sp);sp.loader.exec_module(n)
from training.forecast_fusion_v363 import make
A=ROOT/'training/research-archives/repeat-fit-v373'
def summarize(rows,views):
 out={}
 for length in (2,4,8,16):
  for kind in ('repeat_exit','repeat_continue'):
   ids=[j for j,v in enumerate(views) if v['length']==length and v['kind']==kind];z=[rows[j] for j in ids]
   if z:out[f'L{length}/{kind}']=dict(n=len(z),exact_pitch=sum(x['prediction']==x['target'] for x in z),predicts_same=sum(x['prediction']==x['last'] for x in z),pitch_nll=sum(x['nll'] for x in z)/len(z))
 return out

def main():
 torch.set_num_threads(1);A.mkdir(exist_ok=True);proto=json.loads((n.R/'repeat-coverage-v372-protocol.json').read_text());cp=ROOT/'training/research-archives/repeat-trajectories-v371/rows.json.gz';assert n.sha(cp)==proto['coverage_data_sha256'];corpus=json.loads(gzip.decompress(cp.read_bytes()));views=[];arrays=[]
 for row in corpus:
  for length in row['allowed_lengths']:
   history=row['input'][-length:];p,i,num,l=n.b.note_arrays(history);arrays.append(dict(pitch=p,interval=i,numeric=num,lengths=torch.tensor(l),progress=n.b.history_progress(history)[0],target=torch.tensor(row['positive'][0]['pitch'])));views.append(dict(source_position=row['source_position'],group=row['group'],kind=row['kind'],length=length))
 assert views==json.loads(gzip.decompress((n.A/'views.json.gz').read_bytes()));f={k:torch.stack([x[k] for x in arrays]) for k in arrays[0]};vocab=json.loads((n.p.p.n.e.DATA/'train-vocabulary.json').read_text());items=[]
 for seed in (17,29):items.append((f'parent-{seed}',seed,n.R/f'trajectory-preference-v367-preference-{seed}.json',n.b.A))
 for seed in (17,29):
  for arm in ('control','coverage'):items.append((f'{arm}-{seed}',seed,n.R/f'repeat-coverage-v372-{arm}-{seed}.json',n.A))
 results=[];scalar=0
 for label,seed,rp,base in items:
  report=json.loads(rp.read_text());archive=base/report['archive'];assert n.sha(archive)==report['archive_sha256']
  with tarfile.open(archive) as tf:m=make(vocab,load(tf.extractfile('model.safetensors').read()),seed,'forecast')
  m.eval();rows=[]
  with torch.inference_mode():
   for start in range(0,len(views),128):
    batch={k:x[start:start+128] for k,x in f.items()};h=m.encode(**{k:batch[k] for k in ('pitch','interval','numeric','lengths','progress')});last=batch['pitch'][torch.arange(len(h)),batch['lengths']-1];z=m.pitch_logits(h,last);pred=z.argmax(-1);nll=torch.nn.functional.cross_entropy(z,batch['target'],reduction='none')
    for j in range(len(h)):rows.append(dict(view_index=start+j,target=int(batch['target'][j]),last=int(last[j]),prediction=int(pred[j]),nll=float(nll[j])))
   selected=sorted({next(j for j,v in enumerate(views) if v['length']==length and v['kind']==kind) for length in (2,4,8,16) for kind in ('repeat_exit','repeat_continue') if any(v['length']==length and v['kind']==kind for v in views)})
   for j in selected:
    q={k:x[j:j+1] for k,x in f.items()};h=m.encode(**{k:q[k] for k in ('pitch','interval','numeric','lengths','progress')});last=q['pitch'][0,q['lengths'][0]-1];z=m.pitch_logits(h,last[None])[0];assert int(z.argmax())==rows[j]['prediction'];assert abs(float(torch.logsumexp(z,0)-z[q['target'][0]])-rows[j]['nll'])<1e-5;scalar+=1
  summary=summarize(rows,views);path=A/f'{label}.json.gz';path.write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0));r=dict(label=label,parent_report_sha256=n.sha(rp),model_archive_sha256=n.sha(archive),queries=len(rows),fit=summary,archive=path.name,sha256=n.sha(path));results.append(r);print('FIT',label,summary['L2/repeat_exit'],summary['L2/repeat_continue'],flush=True)
 out=dict(complete=True,optimizer_updates=0,implementation_sha256=n.sha(Path(__file__)),source_data_sha256=n.sha(cp),coverage_protocol_sha256=n.sha(n.R/'repeat-coverage-v372-protocol.json'),queries_total=sum(x['queries'] for x in results),selected_scalar_queries_independently_checked=scalar,results=results,scope='TRAIN-only firstnextpitch onall1458authenticviews of377sourcepositions,6models. Real nextpitch, separatecontinue/exit, sameprediction diagnostic isnot exactexitcorrect. Batch128scalarchecks tolerance1e-5. No fitting/sampling/thresholdchange, no DEV/listening acceptance. Parent377positions alreadyordinaryTRAIN; new372objective addssequencecoverage.',installed=False);n.write(n.R/'repeat-fit-v373-audit.json',out)
if __name__=='__main__':main()
