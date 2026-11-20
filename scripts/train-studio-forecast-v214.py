#!/usr/bin/env python3
"""Matched constant-prior versus own-forecast-conditioned next-note readout."""
import json,sys,tarfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import LENGTHS,sha,load_candidates,make_vocab,prepare_line,labels_for,source_scores,dev_scores,sketch_rollouts
from training.repertoire_midi_trial import admit_repertoire,expand_parent_heads
from training.midi_observation import runtime_window_notes,midi_note_history
from training.relative_midi_model import RelativeMidiModel
from training.forecast_midi_model import ForecastMidiModel,expand_forecast_parent,forecast_labels,forecast_loss
from training.batched_midi_queries import prepare_history,query_histories
from training.attack_onset_delta import onset_attack_loss
from training.studio_training_gate import evaluate_gate

def write(p,r):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(r,indent=2)+'\n');t.replace(p)

def mechanism(model,dev):
 model.eval();out=[]
 with torch.inference_mode():
  for length in (4,16):
   prepared=[];ids=list(range(len(dev['targets'])))
   for i in ids:
    notes,_=runtime_window_notes(dev['notes'],i,length,dev['meter']);prepared.append(prepare_history(midi_note_history(notes,dev['meter'])))
   raw=query_histories(model,prepared);target,mask=forecast_labels(dev,ids);events=model.event_logits(raw);uniform=torch.ones_like(raw[5])/255@model.forecast_embedding;ablated=[raw[k]+head(uniform) for k,head in enumerate(model.forecast_readouts)];out.append(dict(history_length=length,forecast_positions=int(mask.sum()),forecast_pitch_accuracy=float((raw[5][mask].argmax(-1)==target[mask]).float().mean()),forecast_CE=float(forecast_loss(raw[5],target,mask)),next_pitch_modes_different_from_uniform_branch=int((events[0].argmax(-1)!=ablated[0].argmax(-1)).sum()),positions=len(ids)))
 return dict(development=out,readout_squared_norm=sum(float(h.weight.square().sum()) for h in model.forecast_readouts))

def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-forecast-v214.json'
 if rp.exists() and json.loads(rp.read_text()).get('complete'):print('Already complete;0new updates');return
 oldtrain,dev,_=load_candidates(ROOT);newtrain,_=admit_repertoire(ROOT);base=json.loads((ROOT/'training/reports/studio-relative-v203-protocol.json').read_text());oldv=base['vocab'];v=make_vocab(oldv,oldtrain+newtrain);control_path=ROOT/'training/reports/studio-repertoire-v206.json';ordinary=json.loads(control_path.read_text());folder=ROOT/'training/research-archives/studio-forecast-v214';folder.mkdir(exist_ok=True);parents={str(s):ROOT/f'training/research-archives/studio-relative-v203/relative-{s}-1024.pt' for s in (17,29)}
 p=dict(date='2026-11-20',seeds=[17,29],arms=['constant_prior','conditioned'],updates_per_run=512,batch_size=60,learning_rate=.001,forecast_weight=.25,horizon=8,vocab=v,parents={s:sha(path) for s,path in parents.items()},ordinary_control_sha256=sha(control_path),event_audit_sha256=sha(ROOT/'training/reports/studio-event-support-v213-audit.json'),gates=base['gates'],design='Matched warm relative GRU and native five output heads, plus shared255class horizon-displacement head,255x16forecast embeddings and zero-initialized16-to-event readouts. Same state tensors per seed and initial parent outputs. Both train identical source CE plus0.25genuine8future-attack displacement CE. Constant-prior arm conditions event readouts on uniform embedding mean, a learned context-independent bias; conditioned arm uses its OWN predicted softmax distribution. No teacher-goal substitution at training or inference. Extra readouts/embeddings active in both arms; shared forecast head auxiliary in both. No fixed endpoint, source retrieval, reranking, caps, forced turns or note corrections.',admission='Only old6049positions optimized; same v206expanded timing vocab. Sitt scored for historical transfer only. Arban excluded. Whole source grouping/provenance unchanged. Not commercial/legal or aesthetic clearance.',acceptance='Fixedfinal512and both seeds. Conditioned must pass generic failure/retention/minimum-benefit gates versus constant-prior matched final, own initial parent, AND ordinary v206old-only final; plus zero direction12/constant_interval8sketches. No best seed/checkpoint or changed thresholds. Historical Grieg119positions and12sketches reused, not blind/listening acceptance.',scope='Conditional extension of prior v113/v192future auxiliary family, not a new established remedy. A displacement8attacks ahead is NOT an annotated phrase boundary or persistent committed plan. Test whether predicted forecast feedback helps beyond shared auxiliary supervision.',installed=False,promoted=False)
 pp=ROOT/'training/reports/studio-forecast-v214-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==p
 else:write(pp,p)
 for line in oldtrain+newtrain+[dev]:prepare_line(line,v)
 works={}
 for i,line in enumerate(oldtrain):works.setdefault(line['work'],[]).append(i)
 cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];cache={};runs=[]
 for seed in (17,29):
  original=torch.load(parents[str(seed)],weights_only=False)['model'];parent=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);expanded=expand_parent_heads(original,oldv,v);parent.load_state_dict(expanded);parent.eval();parent_sketches=sketch_rollouts(parent,cases,v);same_state=None
  for arm in p['arms']:
   torch.manual_seed(214000+seed);model=ForecastMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),arm=='conditioned');model.load_state_dict(expand_forecast_parent(expanded,model))
   if same_state is None:same_state={k:t.clone() for k,t in model.state_dict().items()}
   else:assert all(torch.equal(t,same_state[k]) for k,t in model.state_dict().items())
   resultfile=folder/f'{arm}-{seed}.json'
   if resultfile.exists():runs.append(json.loads(resultfile.read_text()));continue
   model.eval();initial=dict(source=source_scores(model,oldtrain),development=dev_scores(model,dev),sketches=sketch_rollouts(model,cases,v));assert initial['sketches']==parent_sketches;opt=torch.optim.AdamW(model.parameters(),lr=.001);g=torch.Generator().manual_seed(201000+seed);curve=[];start=0
   for step in (128,256,384,512):
    path=folder/f'{arm}-{seed}-{step}.pt'
    if path.exists():ck=torch.load(path,weights_only=False);assert ck['protocol_sha256']==sha(pp);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);g.set_state(ck['generator']);curve=ck['curve'];start=step
   for step in range(start,512):
    model.train();opt.zero_grad();prepared=[];batches=[];future=[];masks=[]
    for work in sorted(works):
     choices=works[work];li=choices[int(torch.randint(len(choices),(1,),generator=g))];line=oldtrain[li];ids=torch.randint(len(line['targets']),(12,),generator=g).tolist();lengths=[LENGTHS[k] for k in torch.randint(len(LENGTHS),(12,),generator=g).tolist()];batches.append(labels_for(line,ids));t,m=forecast_labels(line,ids,p['horizon']);future.append(t);masks.append(m)
     for index,length in zip(ids,lengths):
      key=(li,index,length)
      if key not in cache:
       notes,_=runtime_window_notes(line['notes'],index,length,line['meter']);cache[key]=prepare_history(midi_note_history(notes,line['meter']))
      prepared.append(cache[key])
    raw=query_histories(model,prepared);events=model.event_logits(raw);b={k:torch.cat([x[k] for x in batches]) for k in batches[0]};base_loss=onset_attack_loss(events,b);f_loss=forecast_loss(raw[5],torch.cat(future),torch.cat(masks));loss=base_loss+p['forecast_weight']*f_loss
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
    loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    if (step+1)%64==0:curve.append(dict(update=step+1,loss=float(loss.detach()),event_loss=float(base_loss.detach()),forecast_loss=float(f_loss.detach()),gradient_norm=float(norm)));print(arm,seed,curve[-1],flush=True)
    if (step+1)%128==0:
     path=folder/f'{arm}-{seed}-{step+1}.pt';tmp=path.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),generator=g.get_state(),updates=step+1,curve=curve,conditioned=arm=='conditioned',protocol_sha256=sha(pp)),tmp);tmp.replace(path)
   model.eval();final=dict(source=source_scores(model,oldtrain),new_source=source_scores(model,newtrain),development=dev_scores(model,dev),sketches=sketch_rollouts(model,cases,v));run=dict(seed=seed,arm=arm,new_updates=512,parameter_count=sum(t.numel() for t in model.parameters()),initial=initial,final=final,mechanism=mechanism(model,dev),curve=curve,checkpoint_sha256=sha(folder/f'{arm}-{seed}-512.pt'));write(resultfile,run);runs.append(run);print('FINISHED',arm,seed,flush=True)
 results=[]
 for seed in (17,29):
  a=next(x for x in runs if x['seed']==seed and x['arm']=='constant_prior');b=next(x for x in runs if x['seed']==seed and x['arm']=='conditioned');ref=next(x for x in ordinary['runs'] if x['seed']==seed and x['arm']=='old_only');results.append(dict(seed=seed,matched=evaluate_gate(a,b,p['gates']),parent=evaluate_gate(dict(final=b['initial']),b,p['gates']),ordinary=evaluate_gate(ref,b,p['gates']),no_direction_or_constant_interval=all(not(s['same_direction12'] or s['constant_interval8']) for s in b['final']['sketches'])))
 archive=folder/'recoverable-v214.tar.gz'
 with tarfile.open(archive,'w:gz') as f:
  f.add(pp,arcname=pp.name)
  for seed in (17,29):f.add(parents[str(seed)],arcname=f'parent-{seed}.pt')
  for run in runs:
   path=folder/f"{run['arm']}-{run['seed']}-512.pt";ck=torch.load(path,weights_only=False);assert ck['updates']==512 and all(int(s['step'])==512 for s in ck['optimizer']['state'].values());f.add(path,arcname=path.name)
 accepted=all(all(x[key]['pilot_effective'] for key in ('matched','parent','ordinary')) and x['no_direction_or_constant_interval'] for x in results);write(rp,dict(complete=True,new_optimizer_updates=2048,protocol_sha256=sha(pp),runs=runs,per_seed=results,archive_sha256=sha(archive),pilot_screen_passed=accepted,reserved_model_queries=0,music_quality_verified=False,promoted=False,installed=False));print('COMPLETE prior_screen',accepted,flush=True)
if __name__=='__main__':main()
