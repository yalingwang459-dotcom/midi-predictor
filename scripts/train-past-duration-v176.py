#!/usr/bin/env python3
"""Matched continuation with visible past duration/mask versus zero-channel control."""
import gzip,hashlib,importlib.util,json,sys
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.past_duration_timeline import duration_history,duration_batch,append_duration_generated,PastDurationTimelineModel,expanded_parent
from training.attack_onset_delta import decode_onset_candidate,onset_attack_loss
from training.fixed_size_batches import full_batches

def helper(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def data():
 base=helper('pastduration176parent','scripts/train-timeline-budget-v175.py');h=base.helper();rows,vocab,deltas,events,trace,timeline,old,batches=h.data();full=duration_history(events);histories=[full[:i+1] for i in range(851)];out={}
 for arm in ('control','past_duration'):
  b=duration_batch(histories,arm=='past_duration')
  for k in ('labels','label_mask','onset_labels','onset_mask'):b[k]=batches['timeline'][k]
  out[arm]=b
 return base,h,rows,vocab,deltas,events,trace,timeline,out

def feedback(model,enabled,rows,vocab,deltas,events,trace):
 key=lambda e:(Q(e['onset_quarters']),Q(e['grace_offset_quarters']));raw=[]
 for index in (0,1,8,32,64,128,256,400,600,800):
  at=trace[rows[index]['source_current_index']];history=duration_history([e for e in events if key(e)<=key(at)]);decisions=[];generated=[];stop='horizon_completed'
  with torch.no_grad():
   for _ in range(96):
    z=model(duration_batch([history],enabled));classes=[int(head[0].argmax()) for head in z];current=history[-1];state=dict(pitch=current['pitch'],is_grace=current['role']=='grace_attack',pending_tie=True,onset_quarters=current['onset_quarters']);record=dict(raw_classes=classes);decisions.append(record)
    try:candidate=decode_onset_candidate(classes,state,vocab['durations'],vocab['waits'],deltas)
    except ValueError as error:record['error']=str(error);stop='invalid_raw_output';break
    record['candidate']=candidate
    if candidate['onset_quarters'] is None:stop='unsupported_grace_timing';break
    if generated:
     gap=Q(candidate['onset_quarters'])-Q(generated[-1]['onset_quarters'])-Q(generated[-1]['notated_duration_quarters']);record['overlap']=gap<0;record['silence_head_disagrees']=gap!=Q(vocab['waits'][classes[3]])
    history=append_duration_generated(history,candidate);generated.append(candidate)
  raw.append(dict(candidate_index=index,events=generated,decisions=decisions,stop=stop))
 counts=Counter()
 for r in raw:
  p=[e['pitch'] for e in r['events']];counts['generated_attacks']+=len(p);counts['same24_cases']+=int(any(len(set(p[j:j+24]))==1 for j in range(len(p)-23)));counts['two_pitch_cycle8_cases']+=int(any(len(set(p[j:j+8]))==2 and all(p[k]==p[k-2] for k in range(j+2,j+8)) for j in range(len(p)-7)));counts['overlaps']+=sum(d.get('overlap',False) for d in r['decisions'][1:]);counts['silence_head_disagreements']+=sum(d.get('silence_head_disagrees',False) for d in r['decisions'][1:])
 return raw,dict(stops=dict(Counter(r['stop'] for r in raw)),**counts)

def main():
 pp=ROOT/'training/reports/past-duration-v176-protocol.json';rp=ROOT/'training/reports/past-duration-v176.json';folder=ROOT/'training/research-archives/past-duration-v176'
 if rp.exists() and json.loads(rp.read_text()).get('complete'):
  assert hashlib.sha256(pp.read_bytes()).hexdigest()==json.loads(rp.read_text())['protocol_sha256'];print('Complete:0newupdates');return
 torch.set_num_threads(1);base,h,rows,vocab,deltas,events,trace,timeline,batches=data();folder.mkdir(exist_ok=True);protocol=dict(date='2026-11-14',parents={str(seed):h.sha(ROOT/f'training/research-archives/timeline-budget-v175/timeline-{seed}-512.pt') for seed in (17,29)},arms=['control','past_duration'],seeds=[17,29],from_step=512,to_step=768,new_updates_per_run=256,batch_size=64,source_candidate_sha256=h.sha(ROOT/'training/research-archives/attack-examples-v166/candidates.json.gz'),comparison='Same parent/model/AdamW/RNG/source IDs/labels/objective/budget. Add2zero-initialized GRU columns and optimizer moments in BOTHarms; controlalwayszero, treatmentpastlog1pduration+knownmask. Current attack duration hidden in BOTHpaths.',scope='Same isolated one-work TRAIN-only Op50sandbox, not heldout/cross-style/global admission. All visible-duration claims must pass prefix audit. No pitch/loop/output repair.',promotion_allowed=False,installed=False)
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:h.write(pp,protocol)
 results=[]
 for seed in (17,29):
  parent=ROOT/f'training/research-archives/timeline-budget-v175/timeline-{seed}-512.pt';original=torch.load(parent,weights_only=False);schedule=list(full_batches(list(range(851)),seed,768,64))
  for arm in protocol['arms']:
   name=f'{arm}-{seed}';resultfile=folder/(name+'.json')
   if resultfile.exists():results.append(json.loads(resultfile.read_text()));continue
   model=PastDurationTimelineModel(len(vocab['durations']),len(vocab['waits']),len(deltas));saved=expanded_parent(original,model);resume=folder/(name+'-640.pt')
   if resume.exists():saved=torch.load(resume,weights_only=False)
   model.load_state_dict(saved['model']);opt=torch.optim.AdamW(model.parameters(),lr=.001);opt.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['rng']);curve=saved['curve'] if resume.exists() else [dict(step=512,**h.fit_metrics(model,batches[arm]),source_changes=base.source_changes(model,batches[arm],rows,timeline,vocab))]
   for step,ids in schedule[saved['step']:]:
    model.train();opt.zero_grad();b=h.subset(batches[arm],ids);loss=onset_attack_loss(model(b),b);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    if step+1 in (640,768):
     curve.append(dict(step=step+1,**h.fit_metrics(model,batches[arm]),source_changes=base.source_changes(model,batches[arm],rows,timeline,vocab)));dest=folder/(name+f'-{step+1}.pt');tmp=dest.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),curve=curve,step=step+1),tmp);tmp.replace(dest);print(name,step+1,curve[-1]['source_fit_loss'],flush=True)
   model.eval();raw,summary=feedback(model,arm=='past_duration',rows,vocab,deltas,events,trace);blob=gzip.compress(json.dumps(raw,separators=(',',':')).encode(),mtime=0);(folder/(name+'-feedback.json.gz')).write_bytes(blob);result=dict(arm=arm,seed=seed,curve=curve,feedback=summary,feedback_sha256=hashlib.sha256(blob).hexdigest(),final_checkpoint_sha256=h.sha(folder/(name+'-768.pt')));h.write(resultfile,result);results.append(result)
 h.write(rp,dict(complete=True,protocol_sha256=h.sha(pp),new_optimizer_updates=1024,results=results,promoted=False,installed=False,scope=protocol['scope']));print('Complete:1024newupdates, no promotion',flush=True)
if __name__=='__main__':main()
