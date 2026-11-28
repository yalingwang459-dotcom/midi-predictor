"""Verify unchanged short-input behavior/parameter count and profile local CPU note inference."""
import importlib.util,sys,json,gzip,tarfile,time,statistics,hashlib
from pathlib import Path
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('runtime383',ROOT/'scripts/window-history-runtime-v383.py');rt=importlib.util.module_from_spec(sp);sp.loader.exec_module(rt)
from training.history_window_v383 import make,arrays
from training.forecast_fusion_v363 import make as oldmake
from training.direct_anchor_v374 import initial_views

def main():
 torch.set_num_threads(1);assert json.loads((rt.base.R/'context-coverage-v380-verification.json').read_text())['complete'];vocab=json.loads((rt.base.p.p.n.e.DATA/'train-vocabulary.json').read_text());rows=json.loads(gzip.decompress((ROOT/'training/research-archives/repeat-trajectories-v371/rows.json.gz').read_bytes()));views,f=initial_views(rows);protocol=json.loads((rt.base.R/'macro-native-v325-protocol.json').read_text());cases=protocol['cases'];unique=[x for x in cases if x['name'] in protocol['greedy_unique_case_names']];full=json.loads(gzip.decompress((ROOT/'training/research-archives/long-history-v382/rows.json.gz').read_bytes()));history=next(x['input_full'] for x in full if len(x['input_full'])>=64);results=[]
 for seed in (17,29):
  r=json.loads((rt.base.R/f'context-coverage-v380-dense-{seed}.json').read_text());path=rt.base.A/r['archive'];assert rt.base.sha(path)==r['archive_sha256']
  with tarfile.open(path) as tf:state=load(tf.extractfile('model.safetensors').read())
  old=oldmake(vocab,state,seed,'forecast');old.eval();a=make(vocab,state,seed,16);b=make(vocab,state,seed,64);a.eval();b.eval();assert sum(p.numel() for p in a.parameters())==sum(p.numel() for p in b.parameters())==sum(p.numel() for p in old.parameters());error=0.
  with torch.inference_mode():
   for start in range(0,len(views),128):
    q={k:x[start:start+128] for k,x in f.items() if k!='target'};h=old.encode(**q)
    for model in (a,b):
     z=model.encode(**q);error=max(error,float((z-h).abs().max()));assert torch.equal(model.pitch_logits(z,q['pitch'][torch.arange(len(z)),q['lengths']-1]).argmax(1),old.pitch_logits(h,q['pitch'][torch.arange(len(h)),q['lengths']-1]).argmax(1))
  assert error<1e-5
  for case in (unique[0],unique[-1],next(x for x in unique if x['name']=='short2-input9-stream17')):assert rt.generate(a,case,vocab,'greedy',24)==rt.legacy_generate(old,case,vocab,'greedy',24)
  profiles={}
  for model in (a,b):
   times=[]
   with torch.inference_mode():
    for j in range(110):
     t=time.perf_counter();q={k:x[None] for k,x in arrays(history,model.window).items()};h=model.encode(**q);p=int(model.pitch_logits(h,q['pitch'][0,q['lengths'][0]-1][None]).argmax());c=h+model.next_pitch(torch.tensor([p]));d=int(model.duration(c.tanh()).argmax());model.wait((c+model.duration_emb(torch.tensor([d]))).tanh()).argmax()
     if j>=10:times.append((time.perf_counter()-t)*1000)
   profiles[str(model.window)]=dict(n=100,median_ms=statistics.median(times),p95_ms=sorted(times)[94],max_ms=max(times))
  assert profiles['64']['p95_ms']<500;results.append(dict(seed=seed,parameter_count=sum(p.numel() for p in a.parameters()),short_hidden_max_error=error,short_argmax_queries=len(views)*2,selected_legacy_greedy_notes_exact=72,CPU1_profiles=profiles));print('NEUTRAL_CPU_PROFILE',seed,profiles,flush=True)
 rt.base.write(rt.base.R/'history-window-v383-preflight.json',dict(complete=True,optimizer_updates=0,implementation_sha256=rt.base.sha(Path(__file__)),model_helper_sha256=rt.base.sha(ROOT/'training/history_window_v383.py'),runtime_helper_sha256=rt.base.sha(ROOT/'scripts/window-history-runtime-v383.py'),results=results,scope='Sameparameters/shortbehavior, serverCPU1includesfeaturebuildandrawfactorizednoteheads. NotHTTPorMacmeasurement, no500msMacguarantee/musicacceptance.',installed=False))
if __name__=='__main__':main()
