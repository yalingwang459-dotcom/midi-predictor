"""Read-only same-weight past-window ablation; no changed targets, progress or output repair."""
import gzip,importlib.util,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('trial383',ROOT/'scripts/train-history-window-v383.py');n=importlib.util.module_from_spec(sp);sp.loader.exec_module(n)

def main():
 assert json.loads((n.R/'history-window-v383-verification.json').read_text())['complete'];_,vocab,*_=n.p.e.setup();corpus=json.loads(gzip.decompress((ROOT/'training/research-archives/long-history-v382/rows.json.gz').read_bytes()));bank={w:n.source_features(corpus,w) for w in (16,64)};eligible=bank[64]['lengths']>16;assert int(eligible.sum())==644;assert torch.equal(bank[16]['target'],bank[64]['target']) and torch.equal(bank[16]['progress'],bank[64]['progress']);results=[];torch.set_num_threads(4)
 for seed in (17,29):
  for arm in ('control','long'):
   r=json.loads((n.R/f'history-window-v383-{arm}-{seed}.json').read_text());path=n.A/r['archive'];assert n.sha(path)==r['archive_sha256']
   with tarfile.open(path) as tf:state=load(tf.extractfile('model.safetensors').read())
   m=n.make(vocab,state,seed,r['window']);m.eval();logits={}
   with torch.inference_mode():
    for w,f in bank.items():
     values=[]
     for start in range(0,len(corpus),128):
      q={k:x[start:start+128] for k,x in f.items()};h=m.encode(**{k:q[k] for k in ('pitch','interval','numeric','lengths','progress')});last=q['pitch'][torch.arange(len(h)),q['lengths']-1];values.append(m.pitch_logits(h,last))
     logits[w]=torch.cat(values)
   a,b=logits[16],logits[64];assert torch.allclose(a[~eligible],b[~eligible],atol=2e-5,rtol=0) and torch.equal(a[~eligible].argmax(1),b[~eligible].argmax(1));short_error=float((a[~eligible]-b[~eligible]).abs().max());delta=(a-b).abs().amax(1);y=bank[16]['target'];loss={w:torch.logsumexp(z,1)-z.gather(1,y[:,None])[:,0] for w,z in logits.items()};p=a.argmax(1);q=b.argmax(1);results.append(dict(seed=seed,arm=arm,model_archive_sha256=r['archive_sha256'],same_weight_actual_history_positions=644,identical_short_history_queries=int((~eligible).sum()),short_history_batch_roundoff_max=short_error,older_context_changes_argmax=int((p[eligible]!=q[eligible]).sum()),older_context_max_abs_logit_delta=float(delta[eligible].max()),older_context_logit_delta_above_1e_minus5=int((delta[eligible]>1e-5).sum()),source_pitch_correct16=int((p[eligible]==y[eligible]).sum()),source_pitch_correct64=int((q[eligible]==y[eligible]).sum()),source_pitch_nll16=float(loss[16][eligible].mean()),source_pitch_nll64=float(loss[64][eligible].mean())))
 n.write(n.R/'history-influence-v384-audit.json',dict(complete=True,optimizer_updates=0,implementation_sha256=n.sha(Path(__file__)),input_verification_sha256=n.sha(n.R/'long-history-v382-verification.json'),training_verification_sha256=n.sha(n.R/'history-window-v383-verification.json'),queries=4*2*len(corpus),results=results,interpretation='Samefittedweightsandfullobservedrepeatprogress;onlyauthenticolderinputnotesdiffer. UsedTRAINanchors,notheldoutmusicorproofallolderinformationisused. Achangeinlogitsisnotimprovedmusic. Nochangedweights/decoder/Studio.',installed=False))
if __name__=='__main__':main()
