#!/usr/bin/env python3
"""Exact-state continuation of all v173arms; tests underfit before redesign."""
import gzip,hashlib,importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.attack_timeline import TimelineAttackModel
from training.attack_onset_delta import onset_attack_loss
from training.fixed_size_batches import full_batches

def helper():
 spec=importlib.util.spec_from_file_location('budget175parent',ROOT/'scripts/train-timeline-comparison-v173.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);return h

def source_changes(model,b,rows,timeline,vocab):
 model.eval()
 with torch.no_grad():z=model(b);p=z[0].argmax(-1).tolist();wait=z[3].argmax(-1).tolist()
 source=[e['pitch'] for e in timeline];truth=[r['target']['pitch'] for r in rows];absolute=[p[i]-127+source[i] for i in range(851)];repeat=[i for i in range(851) if truth[i]==source[i]];pause=[i for i,r in enumerate(rows) if r['target_timing'] is not None and r['target_timing']['intervening_notated_silence_quarters']!='0'];exits=[i for i in range(2,851) if source[i]==source[i-2] and source[i]!=source[i-1] and truth[i]!=source[i-1]]
 assert (len(repeat),len(pause),len(exits))==(12,23,121)
 return dict(true_repeats=len(repeat),repeats_retained=sum(absolute[i]==truth[i] for i in repeat),true_positive_silences=len(pause),silences_detected=sum(vocab['waits'][wait[i]]!='0' for i in pause),source_cycle_exits=len(exits),cycle_exits_exact=sum(absolute[i]==truth[i] for i in exits),exits_wrongly_returning_B=sum(absolute[i]==source[i-1] for i in exits),predicted_semitone_steps=sum(abs(absolute[i]-source[i])==1 for i in range(851)))

def main():
 h=helper();folder=ROOT/'training/research-archives/timeline-budget-v175';report_path=ROOT/'training/reports/timeline-budget-v175.json';pp=ROOT/'training/reports/timeline-budget-v175-protocol.json'
 if report_path.exists() and json.loads(report_path.read_text()).get('complete'):
  assert h.sha(pp)==json.loads(report_path.read_text())['protocol_sha256'];print('Completed experiment:0new updates');return
 torch.set_num_threads(1);rows,vocab,deltas,events,trace,timeline,old,batches=h.data();parents=json.loads((ROOT/'training/reports/timeline-comparison-v173.json').read_text());folder.mkdir(exist_ok=True)
 protocol=dict(date='2026-11-14',parent_report_sha256=h.sha(ROOT/'training/reports/timeline-comparison-v173.json'),diagnosis_sha256=h.sha(ROOT/'training/reports/two-pitch-v174.json'),seeds=[17,29],arms=['written','timeline'],resume_from=256,finish_at=512,new_updates_per_run=256,batch_size=64,continuation='Restore parent model/AdamW/RNG; same uninterrupted shuffled-pass source schedule, same labels/weights/loss/gradientclip. All4parents included.',scope='Same singleOp50TRAIN-only sandbox. No validation/test/generalization claim or global admission; prior budget continuation v159known, not a novel guaranteed cure.',promotion_allowed=False,installed=False)
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:h.write(pp,protocol)
 results=[]
 for parent in parents['results']:
  arm,seed=parent['arm'],parent['seed'];name=f'{arm}-{seed}';rp=folder/(name+'.json')
  if rp.exists():results.append(json.loads(rp.read_text()));continue
  original=ROOT/f'training/research-archives/timeline-comparison-v173/{name}-256.pt';assert h.sha(original)==parent['final_checkpoint_sha256'];resume=folder/(name+'-384.pt');saved=torch.load(resume if resume.exists() else original,weights_only=False);model=TimelineAttackModel(len(vocab['durations']),len(vocab['waits']),len(deltas));model.load_state_dict(saved['model']);optimizer=torch.optim.AdamW(model.parameters(),lr=.001);optimizer.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['rng']);schedule=list(full_batches(list(range(851)),seed,512,64));assert hashlib.sha256(json.dumps(schedule[:256]).encode()).hexdigest()==parent['schedule_sha256'];curve=saved['curve'] if resume.exists() else [dict(step=256,**h.fit_metrics(model,batches[arm]),source_changes=source_changes(model,batches[arm],rows,timeline,vocab))]
  for step,ids in schedule[saved['step']:]:
   model.train();optimizer.zero_grad();b=h.subset(batches[arm],ids);loss=onset_attack_loss(model(b),b);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
   if step+1 in (384,512):
    curve.append(dict(step=step+1,**h.fit_metrics(model,batches[arm]),source_changes=source_changes(model,batches[arm],rows,timeline,vocab)));dest=folder/(name+f'-{step+1}.pt');tmp=dest.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),rng=torch.get_rng_state(),step=step+1,curve=curve),tmp);tmp.replace(dest);print(name,step+1,curve[-1]['source_fit_loss'],flush=True)
  raw,summary=h.feedback(model,arm,rows,vocab,deltas,events,trace,timeline,old);blob=gzip.compress(json.dumps(raw,separators=(',',':')).encode(),mtime=0);(folder/(name+'-feedback.json.gz')).write_bytes(blob);result=dict(arm=arm,seed=seed,new_updates=256,parent_checkpoint_sha256=h.sha(original),final_checkpoint_sha256=h.sha(folder/(name+'-512.pt')),curve=curve,feedback=summary,feedback_sha256=hashlib.sha256(blob).hexdigest());h.write(rp,result);results.append(result)
 h.write(report_path,dict(complete=True,protocol_sha256=h.sha(pp),new_optimizer_updates=1024,results=results,promoted=False,installed=False,scope=protocol['scope']));print('Complete:1024newupdates, no promotion',flush=True)
if __name__=='__main__':main()
