"""Read-only gradient sensitivity to real historical input tokens; not a music metric."""
import gzip,importlib.util,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load
from torch.nn.utils.rnn import pack_padded_sequence
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('trial383',ROOT/'scripts/train-history-window-v383.py');n=importlib.util.module_from_spec(sp);sp.loader.exec_module(n)
def main():
 assert json.loads((n.R/'history-window-v383-verification.json').read_text())['complete'];vocab=json.loads((n.p.p.n.e.DATA/'train-vocabulary.json').read_text());rows=json.loads(gzip.decompress((ROOT/'training/research-archives/long-history-v382/rows.json.gz').read_bytes()));rows=[x for x in rows if len(x['input_full'])>=64];assert len(rows)==249;f=n.source_features(rows,64);torch.set_num_threads(4);results=[]
 for seed in (17,29):
  report=json.loads((n.R/f'history-window-v383-long-{seed}.json').read_text());path=n.A/report['archive'];assert n.sha(path)==report['archive_sha256']
  with tarfile.open(path) as tf:state=load(tf.extractfile('model.safetensors').read())
  model=n.make(vocab,state,seed,64);model.eval();norms=[];maxerror=0.
  for start in range(0,len(rows),32):
   q={k:z[start:start+32] for k,z in f.items()};pitch,interval,numeric,lengths=[q[k] for k in ('pitch','interval','numeric','lengths')];positions=(torch.arange(64)[None]-(lengths[:,None]-16).clamp_min(0)).remainder(16);x=(model.input(torch.cat([model.pitch_emb(pitch),model.interval_emb(interval),model.numeric(numeric)],-1)).tanh()+model.position(positions)).detach().requires_grad_(True);_,h=model.rnn(pack_padded_sequence(x,lengths,batch_first=True,enforce_sorted=False));encoded=model.fuse(h[-1]+model.progress(q['progress']),pitch[:,-1]);logits=model.pitch_logits(encoded,pitch[:,-1]);logp=logits.log_softmax(-1).gather(1,q['target'][:,None]).sum();gradient=torch.autograd.grad(logp,x)[0];norms.append(gradient.norm(dim=2).detach());
   with torch.no_grad():
    actual=model.encode(**{k:q[k] for k in ('pitch','interval','numeric','lengths','progress')});maxerror=max(maxerror,float((actual-encoded).abs().max()));assert torch.equal(logits.argmax(1),model.pitch_logits(actual,pitch[:,-1]).argmax(1))
  assert maxerror<1e-5;g=torch.cat(norms);recent=g[:,-8:].mean(1);older=g[:,:32].mean(1);bands={str(a)+'-'+str(b):dict(mean=float(g[:,64-b:65-a].mean()),median_per_case=float(g[:,64-b:65-a].mean(1).median())) for a,b in ((1,8),(9,16),(17,32),(33,64))};ratio=older/recent.clamp_min(1e-30);results.append(dict(seed=seed,archive_sha256=report['archive_sha256'],positions=249,hidden_reconstruction_max_error=maxerror,mean_input_gradient_norm_by_lag=bands,median_old33_64_to_recent1_8_gradient_ratio=float(ratio.median()),old_gradient_ratio_below_one_percent=int((ratio<.01).sum())))
 n.write(n.R/'memory-path-v385-audit.json',dict(complete=True,optimizer_updates=0,implementation_sha256=n.sha(Path(__file__)),training_verification_sha256=n.sha(n.R/'history-window-v383-verification.json'),results=results,scope='Localtarget-logprobinputgradienton249usedTRAINcontexts>=64;notglobalcausalproof,heldoutmusic,orinputimportanceequaltoaudiblequality. Supportsdiagnosisonly.',installed=False))
if __name__=='__main__':main()
