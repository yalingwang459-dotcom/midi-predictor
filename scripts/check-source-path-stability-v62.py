#!/usr/bin/env python3
"""Frozen v61 model: 96 accepted notes, no optimization or retrieval changes."""
import sys,json,gzip,hashlib,statistics,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from safetensors.torch import load_file
from training.source_path_model import SourcePathModel,encode_events,realize_path
ROOT=Path(__file__).resolve().parents[1]
def longest(values):
 best=run=0;previous=object()
 for v in values:run=run+1 if v==previous else 1;best=max(best,run);previous=v
 return best
@torch.inference_mode()
def main():
 torch.set_num_threads(1);folder=ROOT/'training/weights/research';meta=json.loads((folder/'source-path-v61.json').read_text())
 for name,info in meta['files'].items():assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==info['sha256']
 memory=json.loads(gzip.decompress((folder/'source-path-v61-memory.json.gz').read_bytes()));roster=json.loads((ROOT/'training/runs/source-path-v61/frozen-inputs.json').read_text())['roster'];m=SourcePathModel();m.load_state_dict(load_file(str(folder/'source-path-v61.safetensors')));m.eval();db=torch.cat([m.embed([encode_events(r['future'],r['context'][-1][2],r['context'][-1]) for r in memory[i:i+128]],'future') for i in range(0,len(memory),128)]);cases=[]
 for r in roster:
  notes=[tuple(n) for n in r['notes']];events=[];paths=[];shapes=[]
  while len(events)<96:
   q=m.embed([encode_events(notes[-32:],notes[-1][2])],'context');scores=(q@db.T)[0]
   for k in torch.argsort(scores,descending=True).tolist():
    src=memory[k];path=realize_path(notes,src['context'],src['future'])
    if path is not None:break
   else:raise ValueError('No source path')
   paths.append(k);shapes.append(tuple((b[2]-a[2],b[0]-a[0]-a[3],b[3]) for a,b in zip([notes[-1]]+path,path)));events.extend(path);notes.extend(path)
  assert len(events)==96 and all(0<=n[2]<=127 and 1<=n[3]<=96 for n in events);assert all(b[0]>=a[0]+a[3] for a,b in zip(notes,notes[1:]));p=[n[2] for n in events];delta=[b-a for a,b in zip(p,p[1:])];small=[];run=0
  for d in delta:run=run+1 if abs(d)<=2 else 0;small.append(run)
  cases.append(dict(id=r['id'],same_pitch_run=longest(p),same_duration_run=longest([n[3] for n in events]),same_or_second_transition_run=max(small),same_memory_path_run=longest(paths),same_transposed_path_shape_run=longest(shapes),paths=paths,events=events))
 report=dict(model_sha256=meta['files']['source-path-v61.safetensors']['sha256'],optimizer_updates=0,predictions_per_context=96,contexts=len(cases),same24_or_longer=sum(c['same_pitch_run']>=24 for c in cases),same_path_three_times_or_more=sum(c['same_memory_path_run']>=3 for c in cases),summary={k:dict(median=statistics.median(c[k] for c in cases),maximum=max(c[k] for c in cases)) for k in ('same_pitch_run','same_duration_run','same_or_second_transition_run','same_memory_path_run','same_transposed_path_shape_run')},cases=cases,scope='Stress test on reused frozen validation prompts, not independent musicality confirmation. All suggestions assumed accepted. No Studio update.')
 (ROOT/'training/reports/source-path-v62-stability.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='cases'},indent=2))
if __name__=='__main__':main()
