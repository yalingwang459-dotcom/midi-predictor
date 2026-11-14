#!/usr/bin/env python3
"""Matched continuation: reset128windows versus causal full-past recurrent state."""
import gzip,hashlib,importlib.util,json,sys
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.persistent_attack_memory import completed_features,PersistentAttackModel
from training.long_attack_window import WindowAttackModel
from training.past_duration_timeline import duration_history,append_duration_generated
from training.attack_onset_delta import decode_onset_candidate,onset_attack_loss
from training.fixed_size_batches import full_batches

def helper():
 spec=importlib.util.spec_from_file_location('persistent180parent',ROOT/'scripts/train-long-window-v178.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);return h

def data():
 h=helper();old,base,parent,rows,vocab,deltas,events,trace,full,batches=h.data();return h,parent,rows,vocab,deltas,events,trace,full,batches[128],completed_features(full[:851])

def subset(batch,ids):
 out={k:v[ids] if torch.is_tensor(v) else v for k,v in batch.items()};width=int(out['lengths'].max())
 for k in ('pitch','role','timing'):out[k]=out[k][:,:width]
 return out

def forward(model,arm,seq,b,ids):return model.queries(seq,ids) if arm=='persistent' else model(subset(b,ids))
def metrics(model,arm,seq,b,rows,full,vocab):
 model.eval()
 with torch.no_grad():
  z=forward(model,arm,seq,b,list(range(851)));loss=float(onset_attack_loss(z,b));pred=[h.argmax(-1) for h in z];acc=[]
  for k in range(4):
   mask=b['label_mask'][:,k];acc.append(float((pred[k][mask]==b['labels'][mask,k]).float().mean()))
  mask=b['onset_mask'];onset=float((pred[4][mask]==b['onset_labels'][mask]).float().mean())
 source=[e['pitch'] for e in full];truth=[r['target']['pitch'] for r in rows];absolute=[int(pred[0][i])-127+source[i] for i in range(851)];repeat=[i for i in range(851) if truth[i]==source[i]];pause=[i for i,r in enumerate(rows) if r['target_timing'] is not None and r['target_timing']['intervening_notated_silence_quarters']!='0'];exits=[i for i in range(2,851) if source[i]==source[i-2] and source[i]!=source[i-1] and truth[i]!=source[i-1]];assert (len(repeat),len(pause),len(exits))==(12,23,121)
 return dict(source_fit_loss=loss,source_fit_head_accuracy=acc,source_fit_onset_accuracy=onset,source_changes=dict(repeats_retained=sum(absolute[i]==truth[i] for i in repeat),silences_detected=sum(vocab['waits'][int(pred[3][i])]!='0' for i in pause),cycle_exits_exact=sum(absolute[i]==truth[i] for i in exits)))

def feedback(model,arm,h,rows,vocab,deltas,events,trace):
 if arm=='window128':return h.feedback(model,128,rows,vocab,deltas,events,trace)
 key=lambda e:(Q(e['onset_quarters']),Q(e['grace_offset_quarters']));raw=[]
 with torch.no_grad():
  for index in (0,1,8,32,64,128,256,400,600,800):
   at=trace[rows[index]['source_current_index']];visible=duration_history([e for e in events if key(e)<=key(at)]);cache,z=model.cache_init(visible);generated=[];decisions=[];stop='horizon_completed'
   for step in range(160):
    classes=[int(head[0].argmax()) for head in z];current=cache['event'];state=dict(pitch=current['pitch'],is_grace=current['role']=='grace_attack',pending_tie=True,onset_quarters=current['onset_quarters']);record=dict(raw_classes=classes);decisions.append(record)
    try:candidate=decode_onset_candidate(classes,state,vocab['durations'],vocab['waits'],deltas)
    except ValueError as error:record['error']=str(error);stop='invalid_raw_output';break
    record['candidate']=candidate
    if candidate['onset_quarters'] is None:stop='unsupported_grace_timing';break
    if generated:
     gap=Q(candidate['onset_quarters'])-Q(generated[-1]['onset_quarters'])-Q(generated[-1]['notated_duration_quarters']);record['overlap']=gap<0;record['silence_head_disagrees']=gap!=Q(vocab['waits'][classes[3]])
    event=append_duration_generated([cache['event']],candidate)[-1];cache,z=model.cache_advance(cache,event);generated.append(candidate)
   raw.append(dict(candidate_index=index,events=generated,decisions=decisions,stop=stop))
 counts=Counter()
 for r in raw:
  p=[e['pitch'] for e in r['events']];counts['generated_attacks']+=len(p);counts['reached96']+=int(len(p)>=96)
  for horizon in (96,160):
   q=p[:horizon];counts[f'same24_by{horizon}']+=int(any(len(set(q[j:j+24]))==1 for j in range(len(q)-23)));counts[f'two_pitch_cycle8_by{horizon}']+=int(any(len(set(q[j:j+8]))==2 and all(q[k]==q[k-2] for k in range(j+2,j+8)) for j in range(len(q)-7)))
  counts['overlaps']+=sum(d.get('overlap',False) for d in r['decisions'][1:]);counts['silence_head_disagreements']+=sum(d.get('silence_head_disagrees',False) for d in r['decisions'][1:])
 return raw,dict(stops=dict(Counter(r['stop'] for r in raw)),**counts)

def main():
 pp=ROOT/'training/reports/persistent-memory-v180-protocol.json';rp=ROOT/'training/reports/persistent-memory-v180.json';folder=ROOT/'training/research-archives/persistent-memory-v180'
 if rp.exists() and json.loads(rp.read_text()).get('complete'):
  assert hashlib.sha256(pp.read_bytes()).hexdigest()==json.loads(rp.read_text())['protocol_sha256'];print('Complete:0newupdates');return
 torch.set_num_threads(1);preflight=json.loads((ROOT/'training/reports/persistent-memory-v179-quick.json').read_text());assert len(preflight['results'])==2 and all(r['visible_prefix_cache_queries_checked']==13 for r in preflight['results']);h,parent,rows,vocab,deltas,events,trace,full,b,seq=data();folder.mkdir(exist_ok=True);protocol=dict(date='2026-11-14',parents={str(seed):parent.sha(ROOT/f'training/research-archives/long-window-v178/window128-{seed}-1024.pt') for seed in (17,29)},arms=['window128','persistent'],seeds=[17,29],from_step=1024,to_step=1280,batch_size=64,new_updates_per_run=256,comparison='Same33input48hiddenGRU parameters/initial model+AdamW+RNG/source query IDs/labels/objective/clip; reset128window vs full causal completed-past states with current-duration-masked query. Same update/query budget, not token/FLOP budget. Persistent inference retains state before current and reprocesses current when it becomes past.',scope='Same isolated singleOp50TRAIN-only sandbox,851source queries; no heldout/generalization or global admission. True-source sequence queries only; no generated gold labels. All40free probes160steps, early failures kept; no output repair.',promotion_allowed=False,installed=False)
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:parent.write(pp,protocol)
 results=[]
 for seed in (17,29):
  original=torch.load(ROOT/f'training/research-archives/long-window-v178/window128-{seed}-1024.pt',weights_only=False);schedule=list(full_batches(list(range(851)),seed,1280,64))
  for arm in protocol['arms']:
   name=f'{arm}-{seed}';resultfile=folder/(name+'.json')
   if resultfile.exists():results.append(json.loads(resultfile.read_text()));continue
   model=PersistentAttackModel(len(vocab['durations']),len(vocab['waits']),len(deltas)) if arm=='persistent' else WindowAttackModel(len(vocab['durations']),len(vocab['waits']),len(deltas),128);resume=folder/(name+'-1152.pt');saved=torch.load(resume,weights_only=False) if resume.exists() else original;model.load_state_dict(saved['model']);opt=torch.optim.AdamW(model.parameters(),lr=.001);opt.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['rng']);curve=saved['curve'] if resume.exists() else [dict(step=1024,**metrics(model,arm,seq,b,rows,full,vocab))]
   for step,ids in schedule[saved['step']:]:
    model.train();opt.zero_grad();batch=subset(b,ids);loss=onset_attack_loss(forward(model,arm,seq,b,ids),batch);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    if step+1 in (1152,1280):
     curve.append(dict(step=step+1,**metrics(model,arm,seq,b,rows,full,vocab)));dest=folder/(name+f'-{step+1}.pt');tmp=dest.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),curve=curve,step=step+1),tmp);tmp.replace(dest);print(name,step+1,curve[-1]['source_fit_loss'],flush=True)
   model.eval();raw,summary=feedback(model,arm,h,rows,vocab,deltas,events,trace);blob=gzip.compress(json.dumps(raw,separators=(',',':')).encode(),mtime=0);(folder/(name+'-feedback.json.gz')).write_bytes(blob);result=dict(arm=arm,seed=seed,curve=curve,feedback=summary,feedback_sha256=hashlib.sha256(blob).hexdigest(),final_checkpoint_sha256=parent.sha(folder/(name+'-1280.pt')));parent.write(resultfile,result);results.append(result)
 parent.write(rp,dict(complete=True,protocol_sha256=parent.sha(pp),new_optimizer_updates=1024,results=results,promoted=False,installed=False,scope=protocol['scope']));print('Complete:1024newupdates, no promotion',flush=True)
if __name__=='__main__':main()
