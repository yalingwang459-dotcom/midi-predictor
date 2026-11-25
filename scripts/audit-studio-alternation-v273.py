"""Natural AB suffixes vs frozen free-rollout loop contexts; no output changes."""
import json,gzip,sys,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import load_candidates,sha
from training.solo_flute_trial import admit_solo
from training.horn_span_sources import admit_horn
from training.relative_midi_model import RelativeMidiModel
from training.midi_observation import midi_note_history,runtime_window_notes
from training.batched_midi_queries import prepare_history,query_histories

def ab(ps):return len(ps)>=4 and ps[-4]==ps[-2] and ps[-3]==ps[-1] and ps[-4]!=ps[-3]
def matrix(m,h):
 p=prepare_history(h);x=m.embed(p['sequence']).clone();x[-1,31:33]=0;x[-1,33:35]=x.new_tensor(p['visible']);return x
def digest(x):return hashlib.sha256(str(tuple(x.shape)).encode()+x.detach().numpy().tobytes()).hexdigest()
def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-alternation-v273.json';assert not rp.exists(),'Frozen result'
 old,dev,_=load_candidates(ROOT);vocpath=ROOT/'training/research-archives/studio-expanded-v268/candidate-segments.json.gz';vocal=json.loads(gzip.decompress(vocpath.read_bytes()));pools=[('old',old),('solo',admit_solo(ROOT)),('horn',admit_horn(ROOT)),('vocal',vocal)];base=json.loads((ROOT/'training/reports/studio-lieder-v272-protocol.json').read_text());trial=json.loads((ROOT/'training/reports/studio-lieder-v272.json').read_text());v=base['vocab'];contexts=[];histories=[];prepared=[];fingerprints=defaultdict(list);symbolic=defaultdict(list);models=[]
 for run in trial['runs']:
  path=ROOT/run['reused_checkpoint'] if run['arm']=='uniform' else ROOT/f"training/research-archives/studio-lieder-v272/{run['arm']}-{run['seed']}-256.pt";assert sha(path)==run['checkpoint_sha256'];m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval();models.append(m)
 with torch.inference_mode():
  for pool,lines in pools:
   for li,l in enumerate(lines):
    ps=[n['pitch'] for n in l['notes']]
    for i in range(3,len(ps)-1):
     if not ab(ps[:i+1]):continue
     ns,_=runtime_window_notes(l['notes'],i,16,l['meter']);h=midi_note_history(ns,l['meter']);x=matrix(models[0],h);pattern=[ps[j+1]-ps[j] for j in range(i-3,i)];ctx=dict(index=len(contexts),pool=pool,line=li,position=i,group=l.get('group',l.get('work')),pitches=ps[i-3:i+1],pattern=pattern,target_interval=ps[i+1]-ps[i],continuation_interval=ps[i-1]-ps[i],kind='continue' if ps[i+1]==ps[i-1] else 'exit',tail4_sha256=digest(x[-4:]));contexts.append(ctx);histories.append(h);prepared.append(prepare_history(h));fingerprints[ctx['tail4_sha256']].append(ctx['index']);symbolic[tuple(pattern)].append(ctx['index'])
  pp=ROOT/'training/reports/studio-alternation-v273-protocol.json';protocol=dict(parent_sha256=sha(ROOT/'training/reports/studio-lieder-v272.json'),vocal_candidates_sha256=sha(vocpath),contexts=contexts,models=[dict(seed=r['seed'],arm=r['arm'],checkpoint_sha256=r['checkpoint_sha256']) for r in trial['runs']],history_length=16,design='All real ABAB source suffixes followed by actual successor from current TRAIN pools, not forced replay. Source teacher-forced queries use actual16suffix; free contexts reconstructed from every saved generated trajectory before each native next query. Compare signed last3interval pattern and exact final4executed inputs, no generated-label invention. Source classification is continue prior2pitch vs leave it; either can be valid music. Native recomputation must match every saved five-head decoded event.',limits='Finite TRAINsource fidelity / saved12prefixes, not fresh blind music or full-state OOD proof. Exact local input nonmatch does not prove missing global state support. Source history16differs from full free history, but final4matching is local-input comparison only. Genuine trills retained, no cap/rerank/retrain.',optimizer_updates=0,installed=False)
  pp.write_text(json.dumps(protocol,indent=2)+'\n');runs=[];trace=[];maxerror=0.
  for run,m in zip(trial['runs'],models):
   z=query_histories(m,prepared)[0];probs=z.softmax(-1);pred=z.argmax(-1)-127;decisions=[]
   for ctx,h,prob,y in zip(contexts,histories,probs,pred):
    _,native=m.cache_init(h);error=float((native[0][0].softmax(-1)-prob).abs().max());maxerror=max(maxerror,error);assert error<2e-5 and int(native[0][0].argmax())-127==int(y);decisions.append(dict(context=ctx['index'],kind=ctx['kind'],predicted_interval=int(y),target_interval=ctx['target_interval'],continuation_interval=ctx['continuation_interval'],p_continue=float(prob[ctx['continuation_interval']+127])))
   free=[];reproduced=0
   for case in run['final']['sketches']:
    notes=[dict(pitch=p,start_beat=i*.5,duration_beats=.5,velocity=80) for i,p in enumerate(case['prefix'])]
    from training.attack_onset_delta import decode_onset_candidate
    from fractions import Fraction as Q
    for step,saved in enumerate(case['events']):
     h=midi_note_history(notes,[4,4]);_,zs=m.cache_init(h);classes=[int(a[0].argmax()) for a in zs];current=h[-1];event=decode_onset_candidate(classes,dict(pitch=current['pitch'],is_grace=False,pending_tie=True,onset_quarters=current['onset_quarters']),v['durations'],v['waits'],v['deltas']);assert event['pitch']==saved['pitch'] and float(Q(event['onset_quarters']))==saved['start_beat'] and float(Q(event['notated_duration_quarters']))==saved['duration_beats'];reproduced+=1
     ps=[n['pitch'] for n in notes]
     if ab(ps):
      x=matrix(models[0],h);pattern=tuple(ps[j+1]-ps[j] for j in range(len(ps)-4,len(ps)-1));symbolic_ids=symbolic.get(pattern,[]);exact=fingerprints.get(digest(x[-4:]),[]);continued=saved['pitch']==ps[-2];p=zs[0][0].softmax(-1);free.append(dict(case=case['case'],step=step,last4=ps[-4:],pattern=list(pattern),generated_pitch=saved['pitch'],continued=continued,p_continue=float(p[ps[-2]-ps[-1]+127]),symbolic_source_contexts=symbolic_ids,exact_tail_source_contexts=exact,matching_source_exit_count=sum(contexts[i]['kind']=='exit' for i in symbolic_ids),matching_source_exit_wrongly_continue=sum(contexts[i]['kind']=='exit' and decisions[i]['predicted_interval']==contexts[i]['continuation_interval'] for i in symbolic_ids)))
     notes.append(dict(saved))
   summary=dict(seed=run['seed'],arm=run['arm'],source_contexts=len(contexts),source_exits=sum(c['kind']=='exit' for c in contexts),source_continues=sum(c['kind']=='continue' for c in contexts),exit_wrongly_continues=sum(d['kind']=='exit' and d['predicted_interval']==d['continuation_interval'] for d in decisions),exit_exact=sum(d['kind']=='exit' and d['predicted_interval']==d['target_interval'] for d in decisions),continue_exact=sum(d['kind']=='continue' and d['predicted_interval']==d['continuation_interval'] for d in decisions),free_ab_contexts=len(free),free_ab_continues=sum(x['continued'] for x in free),free_ab_contexts_with_exact_source_tail=sum(bool(x['exact_tail_source_contexts']) for x in free),saved_events_reproduced=reproduced);runs.append(summary);trace.append(dict(seed=run['seed'],arm=run['arm'],source_decisions=decisions,free_decisions=free));print(summary,flush=True)
  folder=ROOT/'training/research-archives/studio-alternation-v273';folder.mkdir(exist_ok=True);tp=folder/'traces.json.gz';tp.write_bytes(gzip.compress(json.dumps(trace,separators=(',',':')).encode(),mtime=0));out=dict(complete=True,protocol_sha256=sha(pp),trace_sha256=sha(tp),contexts=len(contexts),coverage_by_pool={pool:dict(Counter(c['kind'] for c in contexts if c['pool']==pool)) for pool,lines in pools},runs=runs,maximum_native_probability_error=maxerror,optimizer_updates=0,installed=False,music_quality_verified=False);rp.write_text(json.dumps(out,indent=2)+'\n');print('COMPLETE',flush=True)
if __name__=='__main__':main()
