"""Zero-readout neutrality, independently calculated old-state means and CPU preflight."""
import gzip,importlib.util,json,sys,tarfile,time,statistics
from pathlib import Path
import torch
from safetensors.torch import load
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('previous383',ROOT/'scripts/train-history-window-v383.py');n=importlib.util.module_from_spec(sp);sp.loader.exec_module(n)
from training.early_readout_v386 import make
from training.history_window_v383 import arrays,source_features

def main():
 assert json.loads((n.R/'history-window-v383-verification.json').read_text())['complete'] and json.loads((n.R/'memory-path-v385-audit.json').read_text())['complete'];torch.set_num_threads(1);vocab=json.loads((n.p.p.n.e.DATA/'train-vocabulary.json').read_text());rows=json.loads(gzip.decompress((ROOT/'training/research-archives/long-history-v382/rows.json.gz').read_bytes()));f=source_features(rows,64);cases=json.loads((n.R/'macro-native-v325-protocol.json').read_text())['cases'];history=next(x['input_full'] for x in rows if len(x['input_full'])>=64);results=[]
 for seed in (17,29):
  r=json.loads((n.R/f'history-window-v383-long-{seed}.json').read_text());path=n.A/r['archive'];assert n.sha(path)==r['archive_sha256']
  with tarfile.open(path) as tf:state=load(tf.extractfile('model.safetensors').read())
  old=n.make(vocab,state,seed,64);old.eval();models=[make(vocab,state,seed,arm) for arm in ('control','memory')];counts=[sum(x.numel() for x in m.parameters()) for m in models];assert counts[0]==counts[1]==sum(x.numel() for x in old.parameters())+65536;error=0.
  with torch.inference_mode():
   for start in range(0,len(rows),128):
    q={k:x[start:start+128] for k,x in f.items() if k!='target'};ref=old.encode(**q)
    for m in models:
     m.eval();h=m.encode(**q);error=max(error,float((h-ref).abs().max()));assert torch.equal(h,ref)
  # A nonzero probe matrix makes a faulty/no-op branch detectable before any optimization.
  q={k:x[:73] for k,x in f.items() if k!='target'};q['lengths'] # includes short histories and variable padding
  m=models[1];probe=torch.eye(256)*.01
  with torch.inference_mode():
   m.memory_readout.weight.copy_(probe);pitch,interval,numeric,lengths=[q[k] for k in ('pitch','interval','numeric','lengths')];pos=(torch.arange(64)[None]-(lengths[:,None]-16).clamp_min(0)).remainder(16);x=m.input(torch.cat([m.pitch_emb(pitch),m.interval_emb(interval),m.numeric(numeric)],-1)).tanh()+m.position(pos);packed,hidden=m.rnn(pack_padded_sequence(x,lengths,batch_first=True,enforce_sorted=False));outputs,_=pad_packed_sequence(packed,batch_first=True,total_length=64);means=torch.stack([outputs[j,:int(length)-16].mean(0) if int(length)>16 else hidden[-1,j] for j,length in enumerate(lengths)]);manual=hidden[-1]+means@probe.T+m.progress(q['progress']);assert torch.allclose(m.encode_base(**q),manual,atol=1e-6,rtol=0);m.memory_readout.weight.zero_()
  profiles={}
  for m in models:
   durations=[]
   with torch.inference_mode():
    for j in range(110):
     t=time.perf_counter();q={k:x[None] for k,x in arrays(history,64).items()};h=m.encode(**q);pitch=int(m.pitch_logits(h,q['pitch'][0,q['lengths'][0]-1][None]).argmax());c=h+m.next_pitch(torch.tensor([pitch]));d=int(m.duration(c.tanh()).argmax());m.wait((c+m.duration_emb(torch.tensor([d]))).tanh()).argmax()
     if j>=10:durations.append((time.perf_counter()-t)*1000)
   profiles[m.arm]=dict(n=100,median_ms=statistics.median(durations),p95_ms=sorted(durations)[94]);assert profiles[m.arm]['p95_ms']<500
  for case in (cases[0],cases[-1],next(x for x in cases if x['name']=='short2-input9-stream17')):
   expected=n.rt.generate(old,case,vocab,'greedy',24)
   for m in models:assert n.rt.generate(m,case,vocab,'greedy',24)==expected
  results.append(dict(seed=seed,parameter_count=counts[0],added_parameters=65536,all2478_real_source_hidden_states_bit_neutral_both_arms=True,manual_nonzero_mean_readout_verified=True,selected_legacy_notes_exact=144,CPU1_profiles=profiles));print('PREFLIGHT',seed,profiles,flush=True)
 n.write(n.R/'early-readout-v386-preflight.json',dict(complete=True,optimizer_updates=0,implementation_sha256=n.sha(Path(__file__)),model_helper_sha256=n.sha(ROOT/'training/early_readout_v386.py'),runtime_helper_sha256=n.sha(ROOT/'scripts/window-history-runtime-v383.py'),source_verification_sha256=n.sha(n.R/'long-history-v382-verification.json'),memory_audit_sha256=n.sha(n.R/'memory-path-v385-audit.json'),results=results,scope='ServerCPU1featurebuildandheads,notMac/HTTPbenchmark;onlyadmittedobservedhistory. Extra65536parametersactivebotharms, initialzeroresidualbitneutral. Nooutputrepair.',installed=False))
if __name__=='__main__':main()
