#!/usr/bin/env python3
"""Matched observed-current-info trial; no exit quotas, gates or output repairs."""
import gzip,hashlib,importlib.util,json,sys
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.visible_current_note import visible_history,visible_vector,VisibleCurrentModel,expand_visible_parent
from training.persistent_attack_memory import completed_features
from training.past_duration_timeline import append_duration_generated
from training.attack_onset_delta import decode_onset_candidate,onset_attack_loss
from training.fixed_size_batches import full_batches

def helper():
 spec=importlib.util.spec_from_file_location('current183parent',ROOT/'scripts/train-persistent-memory-v180.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);return h

def data():
 h=helper();old,parent,rows,vocab,deltas,events,trace,full,b,seq=h.data();visible=visible_history(events);metadata=torch.tensor([visible_vector(e) for e in visible[:851]])
 return h,parent,rows,vocab,deltas,events,trace,full,b,seq,metadata

def metrics(model,seq,metadata,b,rows,full,vocab):
 model.eval()
 with torch.no_grad():
  z=model.queries(seq,list(range(851)),metadata);loss=float(onset_attack_loss(z,b));p=[h.argmax(-1) for h in z];acc=[float((p[k][b['label_mask'][:,k]]==b['labels'][b['label_mask'][:,k],k]).float().mean()) for k in range(4)];mask=b['onset_mask'];onset=float((p[4][mask]==b['onset_labels'][mask]).float().mean())
 source=[e['pitch'] for e in full];truth=[r['target']['pitch'] for r in rows];absolute=[int(p[0][i])-127+source[i] for i in range(851)];repeats=[i for i in range(851) if truth[i]==source[i]];exits=[i for i in range(2,851) if source[i]==source[i-2] and source[i]!=source[i-1] and truth[i]!=source[i-1]];extensions=[i for i in range(2,851) if source[i]==source[i-2] and source[i]!=source[i-1] and truth[i]==source[i-1]];pause=[i for i,r in enumerate(rows) if r['target_timing'] is not None and r['target_timing']['intervening_notated_silence_quarters']!='0'];assert (len(repeats),len(exits),len(extensions),len(pause))==(12,121,71,23)
 return dict(source_fit_loss=loss,source_fit_head_accuracy=acc,source_fit_onset_accuracy=onset,source_changes=dict(true_repeats_retained=sum(absolute[i]==truth[i] for i in repeats),cycle_exits_exact=sum(absolute[i]==truth[i] for i in exits),genuine_cycle_extensions_retained=sum(absolute[i]==truth[i] for i in extensions),exits_wrongly_returning_B=sum(absolute[i]==source[i-1] for i in exits),silences_detected=sum(vocab['waits'][int(p[3][i])]!='0' for i in pause)))

def feedback(model,rows,vocab,deltas,events,trace):
 key=lambda e:(Q(e['onset_quarters']),Q(e['grace_offset_quarters']));raw=[]
 with torch.no_grad():
  for index in (0,1,8,32,64,128,256,400,600,800):
   at=trace[rows[index]['source_current_index']];history=visible_history([e for e in events if key(e)<=key(at)]);cache,z=model.cache_init(history);generated=[];decisions=[];stop='horizon_completed'
   for _ in range(160):
    classes=[int(h[0].argmax()) for h in z];e=cache['event'];state=dict(pitch=e['pitch'],is_grace=e['role']=='grace_attack',pending_tie=True,onset_quarters=e['onset_quarters']);record=dict(raw_classes=classes);decisions.append(record)
    try:candidate=decode_onset_candidate(classes,state,vocab['durations'],vocab['waits'],deltas)
    except ValueError as error:record['error']=str(error);stop='invalid_raw_output';break
    record['candidate']=candidate
    if candidate['onset_quarters'] is None:stop='unsupported_grace_timing';break
    if generated:
     gap=Q(candidate['onset_quarters'])-Q(generated[-1]['onset_quarters'])-Q(generated[-1]['notated_duration_quarters']);record['overlap']=gap<0;record['silence_head_disagrees']=gap!=Q(vocab['waits'][classes[3]])
    event=append_duration_generated([cache['event']],candidate)[-1];event.update(visible_local_duration_quarters=candidate['notated_duration_quarters'],visible_outgoing_tie=False);cache,z=model.cache_advance(cache,event);generated.append(candidate)
   raw.append(dict(candidate_index=index,events=generated,decisions=decisions,stop=stop))
 counts=Counter()
 for r in raw:
  p=[e['pitch'] for e in r['events']];counts['generated_attacks']+=len(p);counts['reached96']+=int(len(p)>=96)
  for horizon in (96,160):
   q=p[:horizon];counts[f'same24_by{horizon}']+=int(any(len(set(q[j:j+24]))==1 for j in range(len(q)-23)));counts[f'two_pitch_cycle8_by{horizon}']+=int(any(len(set(q[j:j+8]))==2 and all(q[k]==q[k-2] for k in range(j+2,j+8)) for j in range(len(q)-7)))
  counts['overlaps']+=sum(d.get('overlap',False) for d in r['decisions'][1:]);counts['silence_head_disagreements']+=sum(d.get('silence_head_disagrees',False) for d in r['decisions'][1:])
 return raw,dict(stops=dict(Counter(r['stop'] for r in raw)),**counts)

def main():
 pp=ROOT/'training/reports/visible-current-v183-protocol.json';rp=ROOT/'training/reports/visible-current-v183.json';folder=ROOT/'training/research-archives/visible-current-v183'
 if rp.exists() and json.loads(rp.read_text()).get('complete'):
  assert hashlib.sha256(pp.read_bytes()).hexdigest()==json.loads(rp.read_text())['protocol_sha256'];print('Complete:0newupdates');return
 torch.set_num_threads(1);proof=json.loads((ROOT/'training/reports/visible-current-v182-quick.json').read_text());assert all(r['source_prefixes_checked']==13 for r in proof['results']);h,parent,rows,vocab,deltas,events,trace,full,b,seq,metadata=data();folder.mkdir(exist_ok=True);protocol=dict(date='2026-11-14',parents={str(seed):parent.sha(ROOT/f'training/research-archives/persistent-memory-v180/persistent-{seed}-1280.pt') for seed in (17,29)},seeds=[17,29],arms=['control','visible_current'],from_step=1280,to_step=1536,new_updates_per_run=256,batch_size=64,comparison='Same persistent parent/model/AdamW/RNG/sourcequeryIDs/labels/loss/clip and2zero-padded GRUcolumns+moments in BOTHarms. Treatmentqueryonly sees current FIRSTwritten-head duration+currently observed outgoing-tie symbol; controlquerynewcolumns0. Completed-past newcolumns0always, current future-total channels31:33maskedalways.',scope='Same isolated singleOp50TRAIN-only sandbox; no heldout/global admission. Raw40probes160steps, early stops retained; generated flat note firstduration=own predicted total,tieflagfalse. No source metadata copied onto generated states.',prior_exit_replay_report_sha256=parent.sha(ROOT/'training/REPEAT-REPLAY-V125.md'),prior_note='Targeted exit/repeat replay already has mixed historical costs; NOTreintroduced. No exit quotas/penalties/gates, phrase labels or output repair.',promotion_allowed=False,installed=False)
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:parent.write(pp,protocol)
 results=[]
 for seed in (17,29):
  original=torch.load(ROOT/f'training/research-archives/persistent-memory-v180/persistent-{seed}-1280.pt',weights_only=False);schedule=list(full_batches(list(range(851)),seed,1536,64))
  for arm in protocol['arms']:
   name=f'{arm}-{seed}';resultfile=folder/(name+'.json')
   if resultfile.exists():results.append(json.loads(resultfile.read_text()));continue
   model=VisibleCurrentModel(len(vocab['durations']),len(vocab['waits']),len(deltas),arm=='visible_current');resume=folder/(name+'-1408.pt');saved=torch.load(resume,weights_only=False) if resume.exists() else expand_visible_parent(original,model);model.load_state_dict(saved['model']);opt=torch.optim.AdamW(model.parameters(),lr=.001);opt.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['rng']);curve=saved['curve'] if resume.exists() else [dict(step=1280,**metrics(model,seq,metadata,b,rows,full,vocab))]
   for step,ids in schedule[saved['step']:]:
    model.train();opt.zero_grad();loss=onset_attack_loss(model.queries(seq,ids,metadata),h.subset(b,ids));assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    if step+1 in (1408,1536):
     curve.append(dict(step=step+1,**metrics(model,seq,metadata,b,rows,full,vocab)));dest=folder/(name+f'-{step+1}.pt');tmp=dest.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),curve=curve,step=step+1),tmp);tmp.replace(dest);print(name,step+1,curve[-1]['source_fit_loss'],flush=True)
   model.eval();raw,summary=feedback(model,rows,vocab,deltas,events,trace);blob=gzip.compress(json.dumps(raw,separators=(',',':')).encode(),mtime=0);(folder/(name+'-feedback.json.gz')).write_bytes(blob);result=dict(arm=arm,seed=seed,curve=curve,feedback=summary,feedback_sha256=hashlib.sha256(blob).hexdigest(),final_checkpoint_sha256=parent.sha(folder/(name+'-1536.pt')));parent.write(resultfile,result);results.append(result)
 parent.write(rp,dict(complete=True,protocol_sha256=parent.sha(pp),new_optimizer_updates=1024,results=results,promoted=False,installed=False,scope=protocol['scope']));print('Complete:1024newupdates, no promotion',flush=True)
if __name__=='__main__':main()
