#!/usr/bin/env python3
"""Matched 64/128 windows, unchanged parameter count and source-sample budget."""
import gzip,hashlib,importlib.util,json,sys
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.long_attack_window import window_batch,WindowAttackModel
from training.past_duration_timeline import duration_history,append_duration_generated
from training.attack_onset_delta import decode_onset_candidate,onset_attack_loss
from training.fixed_size_batches import full_batches

def helper():
 spec=importlib.util.spec_from_file_location('long178parent',ROOT/'scripts/train-past-duration-v176.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);return h

def data():
 h=helper();base,parent,rows,vocab,deltas,events,trace,timeline,old=h.data();full=duration_history(events);histories=[full[:i+1] for i in range(851)];batches={}
 for window in (64,128):
  b=window_batch(histories,window)
  for k in ('labels','label_mask','onset_labels','onset_mask'):b[k]=old['past_duration'][k]
  batches[window]=b
 assert all(torch.equal(batches[64][k],old['past_duration'][k]) for k in ('pitch','role','timing','lengths'))
 key=lambda e:(Q(e['onset_quarters']),Q(e['grace_offset_quarters']))
 for i in (0,1,8,32,64,127,128,255,256,400,600,800,850):
  at=trace[rows[i]['source_current_index']];visible=duration_history([e for e in events if key(e)<=key(at)]);b=window_batch([visible],128);a=window_batch([full[:i+1]],128)
  assert all(torch.equal(a[k],b[k]) for k in ('pitch','role','timing','lengths'))
 return h,base,parent,rows,vocab,deltas,events,trace,full,batches

def feedback(model,window,rows,vocab,deltas,events,trace):
 key=lambda e:(Q(e['onset_quarters']),Q(e['grace_offset_quarters']));raw=[]
 for index in (0,1,8,32,64,128,256,400,600,800):
  at=trace[rows[index]['source_current_index']];history=duration_history([e for e in events if key(e)<=key(at)]);decisions=[];generated=[];stop='horizon_completed'
  with torch.no_grad():
   for _ in range(160):
    z=model(window_batch([history],window));classes=[int(head[0].argmax()) for head in z];current=history[-1];state=dict(pitch=current['pitch'],is_grace=current['role']=='grace_attack',pending_tie=True,onset_quarters=current['onset_quarters']);record=dict(raw_classes=classes);decisions.append(record)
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
  p=[e['pitch'] for e in r['events']];counts['generated_attacks']+=len(p);counts['reached96']+=int(len(p)>=96)
  for horizon in (96,160):
   q=p[:horizon];counts[f'same24_by{horizon}']+=int(any(len(set(q[j:j+24]))==1 for j in range(len(q)-23)));counts[f'two_pitch_cycle8_by{horizon}']+=int(any(len(set(q[j:j+8]))==2 and all(q[k]==q[k-2] for k in range(j+2,j+8)) for j in range(len(q)-7)))
  counts['overlaps']+=sum(d.get('overlap',False) for d in r['decisions'][1:]);counts['silence_head_disagreements']+=sum(d.get('silence_head_disagrees',False) for d in r['decisions'][1:])
 return raw,dict(stops=dict(Counter(r['stop'] for r in raw)),**counts)

def main():
 pp=ROOT/'training/reports/long-window-v178-protocol.json';rp=ROOT/'training/reports/long-window-v178.json';folder=ROOT/'training/research-archives/long-window-v178'
 if rp.exists() and json.loads(rp.read_text()).get('complete'):
  assert hashlib.sha256(pp.read_bytes()).hexdigest()==json.loads(rp.read_text())['protocol_sha256'];print('Complete:0newupdates');return
 torch.set_num_threads(1);h,base,parent,rows,vocab,deltas,events,trace,full,batches=data();folder.mkdir(exist_ok=True);protocol=dict(date='2026-11-14',windows=[64,128],seeds=[17,29],parent_sha256={str(seed):parent.sha(ROOT/f'training/research-archives/past-duration-v176/past_duration-{seed}-768.pt') for seed in (17,29)},from_step=768,to_step=1024,new_updates_per_run=256,batch_size=64,comparison='Same33input48hiddenGRU parameters/parent model/AdamW/RNG/source IDs/targets/loss/clip; only visible history maximum64or128. Same sample/update budget, NOTsame token/FLOP cost.',scope='Isolated singleOp50TRAIN-only sandbox,851positions. No new sources, heldout or global admission. All40feedback probes to160steps; first96 and160metrics both retained, early stops failures. No repairs.',preflight='64batch bitexact to frozen v176on all851rows;13visible-prefix checks for128before training, full851audit separate',promotion_allowed=False,installed=False)
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:parent.write(pp,protocol)
 results=[]
 for seed in (17,29):
  original=torch.load(ROOT/f'training/research-archives/past-duration-v176/past_duration-{seed}-768.pt',weights_only=False);schedule=list(full_batches(list(range(851)),seed,1024,64))
  for window in (64,128):
   name=f'window{window}-{seed}';resultfile=folder/(name+'.json')
   if resultfile.exists():results.append(json.loads(resultfile.read_text()));continue
   model=WindowAttackModel(len(vocab['durations']),len(vocab['waits']),len(deltas),window);resume=folder/(name+'-896.pt');saved=torch.load(resume,weights_only=False) if resume.exists() else original;model.load_state_dict(saved['model']);opt=torch.optim.AdamW(model.parameters(),lr=.001);opt.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['rng']);curve=saved['curve'] if resume.exists() else [dict(step=768,**parent.fit_metrics(model,batches[window]))]
   for step,ids in schedule[saved['step']:]:
    model.train();opt.zero_grad();b=parent.subset(batches[window],ids);loss=onset_attack_loss(model(b),b);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    if step+1 in (896,1024):
     curve.append(dict(step=step+1,**parent.fit_metrics(model,batches[window]),source_changes=base.source_changes(model,batches[window],rows,full,vocab)));dest=folder/(name+f'-{step+1}.pt');tmp=dest.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),curve=curve,step=step+1),tmp);tmp.replace(dest);print(name,step+1,curve[-1]['source_fit_loss'],flush=True)
   model.eval();raw,summary=feedback(model,window,rows,vocab,deltas,events,trace);blob=gzip.compress(json.dumps(raw,separators=(',',':')).encode(),mtime=0);(folder/(name+'-feedback.json.gz')).write_bytes(blob);result=dict(window=window,seed=seed,curve=curve,feedback=summary,feedback_sha256=hashlib.sha256(blob).hexdigest(),final_checkpoint_sha256=parent.sha(folder/(name+'-1024.pt')));parent.write(resultfile,result);results.append(result)
 parent.write(rp,dict(complete=True,protocol_sha256=parent.sha(pp),new_optimizer_updates=1024,results=results,promoted=False,installed=False,scope=protocol['scope']));print('Complete:1024newupdates, no promotion',flush=True)
if __name__=='__main__':main()
