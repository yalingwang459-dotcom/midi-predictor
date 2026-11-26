"""Native/feed/cache equivalence and real recurrent gradients; timing only selects threads."""
import contextlib,gzip,importlib.util,io,json,sys,time,gc
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('prior',ROOT/'scripts/train-replay-mixture-v306.py');prior=importlib.util.module_from_spec(s);s.loader.exec_module(prior)
from training.notochord_packed_context import observed_events,features,pitch_logits

def main():
 torch.use_deterministic_algorithms(True);data,old=prior.load_all();new=data['instrumental'];ns=json.loads(gzip.decompress((ROOT/'training/research-archives/instrument-adaptation-v297/source-rows.json.gz').read_bytes()));os=json.loads(gzip.decompress((ROOT/'training/research-archives/notochord-v286/prospective-adaptation-rows.json.gz').read_bytes()));draw=json.loads((ROOT/'training/reports/replay-mixture-v306-training.json').read_text())['results'];draw=next(d for d in draw if d['arm']=='old_replay' and d['seed']==17)['row_draws'][0];nl={(r['row'],r['requested_length']):i for i,r in enumerate(new['records'])};ol={(r['row'],r['requested_length']):i for i,r in enumerate(old['records'])};specs=[('new',i,l) for i,l in zip(draw['common_new'],draw['length_common'])]+[('old',i,l) for i,l in zip(draw['other'],draw['length_other'])];events=[observed_events((ns if d=='new' else os)[i],l) for d,i,l in specs];x=torch.stack([(new if d=='new' else old)['features'][(nl if d=='new' else ol)[i,l]] for d,i,l in specs]);target=torch.tensor([(ns if d=='new' else os)[i]['events'][(ns if d=='new' else os)[i]['target_event_index']]['pitch'] for d,i,l in specs]);obj,_=prior.previous.prior.loader.safe_checkpoint();core=prior.previous.prior.loader.core_module();results=[]
 for threads in (1,4):
  torch.set_num_threads(threads);m=core.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval()
  for name,p in m.named_parameters():p.requires_grad_(name.startswith('rnn.') or name.startswith('projections.1.'))
  with torch.no_grad(),contextlib.redirect_stdout(io.StringIO()):
   packed=features(m,events);assert torch.allclose(packed,x,rtol=1e-4,atol=1e-5);maxdiff=float((packed-x).abs().max())
   for j in range(12):
    m.reset()
    for e in events[j]:m.feed(**e)
    native=(m.h_proj(m.h)+m.instrument_emb(torch.tensor([[1]]))).tanh().flatten();assert torch.allclose(packed[j],native,rtol=1e-4,atol=1e-5)
  params=[p for p in m.parameters() if p.requires_grad];opt=torch.optim.AdamW(params,lr=1e-4);start=time.perf_counter();losses=[]
  for _ in range(2):
   opt.zero_grad(set_to_none=True);loss=torch.nn.functional.cross_entropy(pitch_logits(m,events),target);loss.backward();rnn_grad=sum(float(p.grad.square().sum()) for p in m.rnn.parameters() if p.grad is not None);assert rnn_grad>0;torch.nn.utils.clip_grad_norm_(params,1);opt.step();losses.append(float(loss.detach()))
  elapsed=time.perf_counter()-start;assert any(not torch.equal(p,obj['model_state'][n]) for n,p in m.named_parameters() if n.startswith('rnn.'));results.append(dict(threads=threads,initial_feature_max_difference=maxdiff,native_feed_cases=12,two_updates_seconds=elapsed,losses=losses,rnn_gradient_nonzero=True));del opt,m;gc.collect()
 selected=min(results,key=lambda d:d['two_updates_seconds'])['threads'];out=dict(complete=True,results=results,selected_training_threads=selected,selection='Timing-only choice before main study; not musical/validation selection.4smokeupdates discarded, not production candidates or main training budget.',source_and_target_boundary='Only complete observed prefix events; no future time/velocity/pitch in features.',installed=False)
 (ROOT/'training/reports/packed-context-v307-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
