"""All natural repeated-suffix source contexts, finite-history discrimination audit."""
import json,gzip,sys,hashlib
from pathlib import Path
from collections import defaultdict,Counter
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.relative_midi_model import RelativeMidiModel
from training.batched_midi_queries import prepare_history,query_histories
from training.midi_observation import runtime_window_notes,midi_note_history
from training.studio_task_learning import sha

def matrix(m,h):
 p=prepare_history(h);x=m.embed(p['sequence']).clone();x[-1,31:33]=0;x[-1,33:35]=x.new_tensor(p['visible']);return x
def digest(x):return hashlib.sha256(str(tuple(x.shape)).encode()+x.detach().numpy().tobytes()).hexdigest()
def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-vocal-context-v270.json';assert not rp.exists(),'Frozen result'
 cp=ROOT/'training/research-archives/studio-expanded-v268/candidate-segments.json.gz';lines=json.loads(gzip.decompress(cp.read_bytes()));base=json.loads((ROOT/'training/reports/studio-lieder-v269-protocol.json').read_text());v=base['vocab'];r=json.loads((ROOT/'training/reports/studio-lieder-v269.json').read_text());models=[];specs=[]
 for run in r['runs']:
  path=ROOT/f"training/research-archives/studio-lieder-v269/{run['arm']}-{run['seed']}-256.pt";assert sha(path)==run['checkpoint_sha256'];m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval();models.append(m);specs.append(dict(seed=run['seed'],arm=run['arm'],checkpoint_sha256=sha(path)))
 contexts=[];groups=defaultdict(list)
 with torch.inference_mode():
  for li,line in enumerate(lines):
   ps=[n['pitch'] for n in line['notes']]
   for i in range(3,len(ps)-1):
    if len(set(ps[i-3:i+1]))!=1:continue
    ns,_=runtime_window_notes(line['notes'],i,16,line['meter']);x=matrix(models[0],midi_note_history(ns,line['meter']));ctx=dict(index=len(contexts),line=li,source=line['source'],position=i,group=line['group'],history_length=len(ns),kind='repeat_continue' if ps[i+1]==ps[i] else 'repeat_exit',target=ps[i+1]-ps[i],full_input_sha256=digest(x),tail4_input_sha256=digest(x[-4:]));contexts.append(ctx);groups[(ctx['group'],len(ns),ctx['tail4_input_sha256'])].append(ctx['index'])
  pairs=[];aliases=[]
  for key,ids in groups.items():
   for a in ids:
    for b in ids:
     if contexts[a]['kind']!='repeat_exit' or contexts[b]['kind']!='repeat_continue':continue
     if contexts[a]['full_input_sha256']==contexts[b]['full_input_sha256']:aliases.append([a,b])
     else:pairs.append([a,b])
  pp=ROOT/'training/reports/studio-vocal-context-v270-protocol.json';protocol=dict(source_sha256=sha(cp),models=specs,contexts=contexts,pairs=pairs,full_input_aliases=aliases,lengths=[1,4,8,16,32],design='All29 actual four-equal-pitch contexts from fixed v268 training candidate segments. No response selection. Natural pairs require same collection, same observed16-window length, exact common final4 executed embedded inputs and different earlier inputs. Keep zero pairs/aliases if found, do not relax matching. Length interventions recompute actual causal prefix inputs; retain real source target, no invented future. Four frozen endpoints, no optimization or new decoder.',optimizer_updates=0,limits='TRAINsource fidelity not unique musical correctness; correlated repeated windows. History interventions also reset window-boundary tokens, so not isolated semantic memory proof. Source role/rights and finite-dedup limitations retained. No new heldout model queries.',installed=False)
  pp.write_text(json.dumps(protocol,indent=2)+'\n');summaries=[];traces=[];maximum_error=0.
  for spec,m in zip(specs,models):
   runs={};native_probs=[];matrices=[]
   for length in protocol['lengths']:
    prepared=[];histories=[]
    for ctx in contexts:
     line=lines[ctx['line']];ns,_=runtime_window_notes(line['notes'],ctx['position'],length,line['meter']);h=midi_note_history(ns,line['meter']);prepared.append(prepare_history(h));histories.append(h)
    z=query_histories(m,prepared)[0];probs=z.softmax(-1);pred=z.argmax(-1)-127;decisions=[]
    for ctx,h,prob,y in zip(contexts,histories,probs,pred):
     _,native=m.cache_init(h);np=native[0][0].softmax(-1);err=float((np-prob).abs().max());maximum_error=max(maximum_error,err);assert err<2e-5;assert int(native[0][0].argmax())-127==int(y)
     decisions.append(dict(context=ctx['index'],target=ctx['target'],kind=ctx['kind'],predicted_interval=int(y),repeat_probability=float(prob[127]),target_probability=float(prob[ctx['target']+127])))
    runs[length]=decisions
    if length==16:native_probs=probs;matrices=[matrix(m,h) for h in histories]
   pair_results=[]
   for a,b in pairs:
    assert torch.equal(matrices[a][-4:],matrices[b][-4:]);assert not torch.equal(matrices[a][:-4],matrices[b][:-4]);pair_results.append(dict(exit_context=a,continue_context=b,source_repeat_contrast=float(native_probs[b,127]-native_probs[a,127]),both_binary_modes_correct=runs[16][a]['predicted_interval']!=0 and runs[16][b]['predicted_interval']==0))
   per_length=[]
   for length,decisions in runs.items():per_length.append(dict(length=length,exit_exact=sum(d['kind']=='repeat_exit' and d['target']==d['predicted_interval'] for d in decisions),exit_wrongly_same=sum(d['kind']=='repeat_exit' and d['predicted_interval']==0 for d in decisions),continue_exact=sum(d['kind']=='repeat_continue' and d['predicted_interval']==0 for d in decisions)))
   summaries.append(dict(**spec,by_history_length=per_length,pairs=len(pairs),positive_pair_repeat_contrasts=sum(x['source_repeat_contrast']>1e-6 for x in pair_results),both_binary_modes_correct=sum(x['both_binary_modes_correct'] for x in pair_results)));traces.append(dict(**spec,decisions=runs,pairs=pair_results))
  dest=ROOT/'training/research-archives/studio-vocal-context-v270';dest.mkdir(exist_ok=True);tp=dest/'traces.json.gz';tp.write_bytes(gzip.compress(json.dumps(traces,separators=(',',':')).encode(),mtime=0));out=dict(complete=True,protocol_sha256=sha(pp),trace_sha256=sha(tp),contexts=len(contexts),source_kinds=dict(Counter(c['kind'] for c in contexts)),natural_matched_pairs=len(pairs),aliases=len(aliases),runs=summaries,queries=len(contexts)*len(models)*5,maximum_native_probability_error=maximum_error,optimizer_updates=0,music_quality_verified=False,installed=False);rp.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
