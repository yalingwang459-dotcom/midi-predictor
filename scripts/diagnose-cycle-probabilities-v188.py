#!/usr/bin/env python3
"""Observe raw pitch probabilities on source ABA contexts and unchanged feedback."""
import gzip,importlib.util,json,math,statistics,sys
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.visible_current_note import VisibleCurrentModel,visible_history,visible_vector
from training.persistent_attack_memory import completed_features
from training.causal_tie_attacks import causal_tie_attacks
from training.past_duration_timeline import append_duration_generated

def summarize_distribution(logits,current,previous):
 p=logits.softmax(-1);absolute=torch.arange(255)-127+current;valid=(absolute>=0)&(absolute<=127)
 top=torch.topk(p,5);result=dict(entropy_bits=float(-(p*p.clamp_min(1e-30).log2()).sum()),argmax_pitch=int(absolute[int(p.argmax())]),top5=[dict(pitch=int(absolute[i]),probability=float(p[i])) for i in top.indices],invalid_pitch_mass=float(p[~valid].sum()),same_pitch_probability=float(p[127]))
 if previous is not None:
  index=previous-current+127;outside=valid&(absolute!=current)&(absolute!=previous)
  result.update(return_previous_pitch_probability=float(p[index]),valid_outside_pair_mass=float(p[outside].sum()),argmax_returns_previous=int(p.argmax())==index)
 return result
def cycle8(p):return len(p)==8 and len(set(p))==2 and all(p[k]==p[k-2] for k in range(2,8))
def aggregate(records):
 if not records:return dict(count=0)
 fields=['return_previous_pitch_probability','valid_outside_pair_mass','entropy_bits','invalid_pitch_mass']
 return dict(count=len(records),argmax_returns_previous=sum(r['argmax_returns_previous'] for r in records),**{k:dict(mean=statistics.mean(r[k] for r in records),median=statistics.median(r[k] for r in records)) for k in fields})
def main():
 torch.set_num_threads(1);s=importlib.util.spec_from_file_location('trial187',ROOT/'scripts/train-four-work-v187.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);_,lines,vocab,deltas,_,_=m.data();writer=m.helper();folder=ROOT/'training/research-archives/cycle-probabilities-v188';folder.mkdir(exist_ok=True);oldfolder=ROOT/'training/research-archives/four-work-v187'
 protocol=dict(date='2026-11-15',parents={f'{arm}-{seed}':writer.sha(oldfolder/f'{arm}-{seed}-2048.pt') for seed in (17,29) for arm in ('two_works','four_works')},scope='Diagnostic only: same88v187raw feedback probes; all5265real source contexts per model. Real ABA successors classified only on exact original source histories. Never attach source gold labels to generated states. Source roles/TRAIN/development boundaries unchanged. No weights, output, thresholds, decoding or installer changes.',sampling='All decisions replayed, early errors retained. On-loop decision means last8already generated pitches alternate between exactly2values. Per-case means prevent longer loops being silently treated as independent melodies. Pitch distributions marginal over pitch classes, not full-note joint probabilities, musicity or aesthetic scores.',optimizer_updates=0,installed=False)
 pp=ROOT/'training/reports/cycle-probabilities-v188-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:writer.write(pp,protocol)
 results=[]
 with torch.no_grad():
  for seed in (17,29):
   for arm in ('two_works','four_works'):
    name=f'{arm}-{seed}';model=VisibleCurrentModel(len(vocab['durations']),len(vocab['waits']),len(deltas),True);model.load_state_dict(torch.load(oldfolder/(name+'-2048.pt'),weights_only=False)['model']);model.eval();source=[];feedback=[];checks=0;max_logit_difference=0.;max_probability_difference=0.
    for line in lines:
     z=model.queries(line['seq'],list(range(len(line['rows']))),line['metadata']);pitch=line['seq']['pitch'].tolist()
     for i in range(2,len(pitch)):
      if pitch[i]!=pitch[i-2] or pitch[i]==pitch[i-1]:continue
      truth=line['rows'][i]['target']['pitch'];d=summarize_distribution(z[0][i],pitch[i],pitch[i-1]);source.append(dict(line=line['line'],source_index=i,true_next_pitch=truth,genuine_extension=truth==pitch[i-1],**d))
    for suffix in ('feedback','other-feedback'):
     saved=json.loads(gzip.decompress((oldfolder/(name+'-'+suffix+'.json.gz')).read_bytes()))
     for probe in saved:
      line=next(x for x in lines if x['line']==probe.get('line','op50'));trace=causal_tie_attacks(line['raw_events'])['trace'];index=probe['candidate_index'];key=lambda e:(Q(e['onset_quarters']),Q(e['grace_offset_quarters']));at=trace[line['rows'][index]['source_current_index']];history=visible_history([e for e in line['raw_events'] if key(e)<=key(at)]);cache,z=model.cache_init(history);generated=[];decisions=[]
      for step,record in enumerate(probe['decisions']):
       assert [int(h[0].argmax()) for h in z]==record['raw_classes'];e=cache['event'];previous=history[-2]['pitch'] if len(history)>1 else None;d=summarize_distribution(z[0][0],e['pitch'],previous);d.update(step=step,on_loop=cycle8(generated[-8:]),generated_history=True);decisions.append(d)
       # Independent native full-history queries at fixed checkpoints.
       if step in (0,7,31,159):
        seq=completed_features(history);meta=torch.tensor([visible_vector(x) for x in history]);native=model.queries(seq,[len(history)-1],meta)
        for k in range(5):
         max_logit_difference=max(max_logit_difference,float((native[k]-z[k]).abs().max()));max_probability_difference=max(max_probability_difference,float((native[k].softmax(-1)-z[k].softmax(-1)).abs().max()));assert int(native[k][0].argmax())==record['raw_classes'][k];torch.testing.assert_close(native[k].softmax(-1),z[k].softmax(-1),rtol=1e-4,atol=2e-5)
        checks+=1
       if step>=len(probe['events']):break
       candidate=probe['events'][step];assert record['candidate']==candidate;event=append_duration_generated([cache['event']],candidate)[-1];event.update(visible_local_duration_quarters=candidate['notated_duration_quarters'],visible_outgoing_tie=False);history.append(event);cache,z=model.cache_advance(cache,event);generated.append(candidate['pitch'])
      feedback.append(dict(line=line['line'],candidate_index=index,stop=probe['stop'],generated_attacks=len(generated),decisions=decisions))
    source_exit=[x for x in source if not x['genuine_extension']];source_extend=[x for x in source if x['genuine_extension']];loop=[d for p in feedback for d in p['decisions'] if d['on_loop']];case_means=[]
    for probe in feedback:
     a=[d for d in probe['decisions'] if d['on_loop']]
     if a:case_means.append(dict(line=probe['line'],candidate_index=probe['candidate_index'],on_loop_decisions=len(a),return_probability_mean=statistics.mean(d['return_previous_pitch_probability'] for d in a),outside_pair_mass_mean=statistics.mean(d['valid_outside_pair_mass'] for d in a),entropy_bits_mean=statistics.mean(d['entropy_bits'] for d in a),argmax_returns_previous=sum(d['argmax_returns_previous'] for d in a)))
    raw=dict(source_contexts=source,feedback=feedback);path=folder/(name+'.json.gz');path.write_bytes(gzip.compress(json.dumps(raw,separators=(',',':')).encode(),mtime=0));result=dict(seed=seed,arm=arm,source_exits=aggregate(source_exit),source_genuine_extensions=aggregate(source_extend),generated_on_loop=aggregate(loop),on_loop_cases=len(case_means),case_means=case_means,raw_probes=len(feedback),native_cache_queries_checked=checks,native_cache_max_absolute_logit_difference=max_logit_difference,native_cache_max_absolute_probability_difference=max_probability_difference,native_cache_argmax_identical=True,raw_sha256=writer.sha(path),checkpoint_unchanged=writer.sha(oldfolder/(name+'-2048.pt'))==protocol['parents'][name]);results.append(result);print({k:v for k,v in result.items() if k!='case_means'},flush=True)
 writer.write(ROOT/'training/reports/cycle-probabilities-v188.json',dict(complete=True,protocol_sha256=writer.sha(pp),results=results,optimizer_updates=0,installed=False,promoted=False,scope=protocol['scope']))
if __name__=='__main__':main()
