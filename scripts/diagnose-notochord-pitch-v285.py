"""Observe native pitch probabilities without steering, replay all frozen v282 events."""
import contextlib,gzip,importlib.util,io,json,sys,math
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
s=importlib.util.spec_from_file_location('base',ROOT/'scripts/benchmark-notochord-v282.py');base=importlib.util.module_from_spec(s);s.loader.exec_module(base)
def main():
 torch.set_num_threads(1);obj,_=base.loader.safe_checkpoint();source=base.loader.core_module();m=source.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval();del obj
 cons=source.EventConstraints(note_on_map={1:set(range(128))},note_off_map={1:set(range(128))},max_polyphony=1)
 pp=ROOT/'training/reports/notochord-v282-benchmark-protocol.json';tp=ROOT/'training/research-archives/notochord-v282/traces.json.gz';protocol=json.loads(pp.read_text());traces=json.loads(gzip.decompress(tp.read_bytes()));captured=[];original=m._sample
 def observe(modality,ctx,event,cons):
  if modality=='p':
   logits=m.projection('p')(ctx.tanh()).flatten().clone();support=event.support.marginal_pitch();mask=torch.full_like(logits,-torch.inf);ids=sorted(support);mask[ids]=logits[ids];p=mask.softmax(-1);dist=sys.modules[source.__package__+'.distributions'];p=dist.reweight_top_p(p,cons.pitch_temp);p=dist.do_truncate_quantile(p,*cons.truncate_quantile_pitch);p.nan_to_num_(1e-5);p=p/p.sum();captured.append(p.tolist())
  return original(modality,ctx,event,cons)
 m._sample=observe;records=[]
 with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
  for d in traces:
   c=protocol['cases'][d['case']];events=base.encode_event_prefix(c['prefix'],len(c['prefix'])-1,80)['events'];m.reset()
   for e in events:m.feed(**e)
   base.seed_all(d['actual_sampling_seed']);history=[n['pitch'] for n in c['prefix']]
   for index,pair in enumerate(d['native_pairs']):
    captured.clear();on=m.sample(cons=cons,order='vtip',predict_end=True).as_dict();m.feed(**on);off=m.sample(cons=cons,order='vtip',predict_end=True).as_dict();m.feed(**off)
    assert on==pair['on'] and off==pair['off'],(d['case'],d['base_sampling_seed'],index)
    assert len(captured)==1,'Expected one stochastic pitch choice per pair';p=np.array(captured[0]);chosen=on['pitch'];previous=history[-1];run=0
    for pitch in reversed(history):
     if pitch!=previous:break
     run+=1
    top=np.argsort(-p)[:8];records.append(dict(case=d['case'],domain=d['domain'],stream=d['base_sampling_seed'],step=index,previous=previous,preceding_same_run=run,chosen=chosen,chosen_probability=float(p[chosen]),chosen_rank=int(1+sum(p>p[chosen])),previous_probability=float(p[previous]),previous_rank=int(1+sum(p>p[previous])),outside_previous_mass=float(1-p[previous]),entropy_nats=float(-sum(p[p>0]*np.log(p[p>0]))),top8=[dict(pitch=int(k),probability=float(p[k])) for k in top]));history.append(chosen)
 selected=[r for r in records if r['preceding_same_run']>=3];continuing=[r for r in selected if r['chosen']==r['previous']];exits=[r for r in selected if r['chosen']!=r['previous']]
 out=dict(complete=True,source_protocol_sha256=base.sha(pp),source_trace_sha256=base.sha(tp),exact_native_pairs=1824,probability_scope='Native pitch conditional on sampled velocity/time and fixed piano, support mask, default top_p=1 and full pitch quantiles. Not an unconditional next-note distribution. Observer adds no RNG draw or inference steering.',after_at_least_three_same=dict(decisions=len(selected),continue_count=len(continuing),exit_count=len(exits),repeat_is_top1=sum(r['previous_rank']==1 for r in selected),mean_repeat_probability=float(np.mean([r['previous_probability'] for r in selected]))),interpretation='Observed self-generated and fixture histories; descriptive, not causal proof or independent quality evaluation. Repeat probability may coexist with alternatives; outside mass alone does not certify musicality.',optimizer_updates=0,installed=False,decisions=records)
 (ROOT/'training/reports/notochord-v285-pitch-diagnostic.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='decisions'},indent=2))
if __name__=='__main__':main()
