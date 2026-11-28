"""Read-only same-final-weight early/final-state readout ablation; no new training or selection."""
import gzip,importlib.util,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('trial386',ROOT/'scripts/train-early-readout-v386.py');n=importlib.util.module_from_spec(sp);sp.loader.exec_module(n)

def gradient_probe(model,features):
 from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence
 ids=torch.where(features['lengths']==64)[0];assert len(ids)==249;norms=[];model.eval();torch.set_num_threads(4);error=0.
 for start in range(0,len(ids),32):
  q={k:x[ids[start:start+32]] for k,x in features.items()};p,it,num,l=[q[k] for k in ('pitch','interval','numeric','lengths')];pos=(torch.arange(64)[None]-(l[:,None]-16).clamp_min(0)).remainder(16);x=(model.input(torch.cat([model.pitch_emb(p),model.interval_emb(it),model.numeric(num)],-1)).tanh()+model.position(pos)).detach().requires_grad_(True);packed,h=model.rnn(pack_padded_sequence(x,l,batch_first=True,enforce_sorted=False));out,_=pad_packed_sequence(packed,batch_first=True,total_length=64);context=out[:,:48].mean(1) if model.arm=='memory' else h[-1];hidden=model.fuse(h[-1]+model.memory_readout(context)+model.progress(q['progress']),p[:,-1]);logits=model.pitch_logits(hidden,p[:,-1]);logp=logits.log_softmax(-1).gather(1,q['target'][:,None]).sum();g=torch.autograd.grad(logp,x)[0];norms.append(g.norm(dim=2).detach())
  with torch.no_grad():error=max(error,float((model.encode(**{k:q[k] for k in ('pitch','interval','numeric','lengths','progress')})-hidden).abs().max()))
 assert error<2e-6;g=torch.cat(norms);ratio=g[:,:32].mean(1)/g[:,-8:].mean(1).clamp_min(1e-30);return dict(positions=249,hidden_reconstruction_max_error=error,median_old33_64_to_recent1_8_gradient_ratio=float(ratio.median()),old_gradient_ratio_below_one_percent=int((ratio<.01).sum()))

def main():
 assert json.loads((n.R/'early-readout-v386-verification.json').read_text())['complete'];vocab=json.loads((n.p.p.n.e.DATA/'train-vocabulary.json').read_text());rows=json.loads(gzip.decompress((ROOT/'training/research-archives/long-history-v382/rows.json.gz').read_bytes()));f=n.source_features(rows,64);long=f['lengths']>16;assert int(long.sum())==644;protocol=json.loads((n.R/'macro-native-v325-protocol.json').read_text());unique=[x for x in protocol['cases'] if x['name'] in protocol['greedy_unique_case_names']];selected=[unique[0],unique[-1],next(x for x in unique if x['name']=='short2-input9-stream17')];results=[];generated=[]
 for seed in (17,29):
  for fitted in ('control','memory'):
   report=json.loads((n.R/f'early-readout-v386-{fitted}-{seed}.json').read_text());path=n.A/report['archive'];assert n.sha(path)==report['archive_sha256']
   with tarfile.open(path) as tf:state=load(tf.extractfile('model.safetensors').read())
   model=n.make(vocab,state,seed,fitted);model.eval();logits={};notes={};torch.set_num_threads(4)
   with torch.inference_mode():
    for mode in ('control','memory'):
     model.arm=mode;values=[]
     for start in range(0,len(rows),128):
      q={k:x[start:start+128] for k,x in f.items()};h=model.encode(**{k:q[k] for k in ('pitch','interval','numeric','lengths','progress')});values.append(model.pitch_logits(h,q['pitch'][torch.arange(len(h)),q['lengths']-1]))
     logits[mode]=torch.cat(values)
   a,b=logits['control'],logits['memory'];assert torch.equal(a[~long],b[~long]);target=f['target'];loss={k:torch.logsumexp(z,1)-z.gather(1,target[:,None])[:,0] for k,z in logits.items()};summary=dict(seed=seed,fitted_arm=fitted,archive_sha256=report['archive_sha256'],long_positions=644,short1834_logits_bit_exact=True,long_argmax_changes=int((a[long].argmax(1)!=b[long].argmax(1)).sum()),max_long_logit_delta=float((a[long]-b[long]).abs().max()),correct={k:int((z[long].argmax(1)==target[long]).sum()) for k,z in logits.items()},nll={k:float(z[long].mean()) for k,z in loss.items()});torch.set_num_threads(1)
   for mode in ('control','memory'):
    model.arm=mode;notes[mode]=[n.rt.generate(model,c,vocab,'greedy',128) for c in selected];generated.extend(dict(seed=seed,fitted_arm=fitted,readout_mode=mode,**z) for z in notes[mode])
   effect=[]
   for c,x,y in zip(selected,notes['control'],notes['memory']):
    minimum_shared=max(0,17-len(c['events'])//2);assert x['pairs'][:minimum_shared]==y['pairs'][:minimum_shared];first=next((j for j,(a,b) in enumerate(zip(x['pairs'],y['pairs'])) if a!=b),None);assert first is None or first>=minimum_shared;effect.append(dict(case=c['name'],first_pair_difference_zero_based=first,shared_prefix_required=minimum_shared,control_flags=x['flags'],memory_flags=y['flags']))
   summary['selected_native_effect']=effect;model.arm=fitted;summary['actual_fitted_readout_gradient']=gradient_probe(model,f);results.append(summary)
 out=n.A/'readout-effect-v387-generated.json.gz';out.write_bytes(gzip.compress(json.dumps(generated,separators=(',',':')).encode(),mtime=0));n.write(n.R/'readout-effect-v387-audit.json',dict(complete=True,optimizer_updates=0,implementation_sha256=n.sha(Path(__file__)),training_verification_sha256=n.sha(n.R/'early-readout-v386-verification.json'),source_queries=19824,generated_pairs=3072,generated_archive=out.name,generated_archive_sha256=n.sha(out),results=results,scope='Samefittedweights/input/progress, onlyreadoutsourcechanges. Counterfactualmodewasnottrainedforthatmodel;notanewmatchedtrainingarm,heldoutmusicmetricoracceptance. Selected3knownprimers,notall55. Nooutputrepair/installedchange.',installed=False))
if __name__=='__main__':main()
