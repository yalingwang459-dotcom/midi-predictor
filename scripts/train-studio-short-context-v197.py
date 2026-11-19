#!/usr/bin/env python3
"""Matched actual-MIDI task trial: full-history versus observed suffix training."""
import copy,gzip,hashlib,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import LENGTHS,sha,load_candidates,make_vocab,prepare_line,labels_for,short_query,source_scores,dev_scores,sketch_rollouts
from training.observed_attack_progress import ObservedProgressModel
from training.expanded_training_data import expand_state
from training.attack_onset_delta import onset_attack_loss

def write(p,x):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(p)
def main():
 rp=ROOT/'training/reports/studio-short-context-v197.json'
 if rp.exists() and json.loads(rp.read_text()).get('complete'):print('Already complete;0 new updates');return
 torch.set_num_threads(1);train,dev,admission=load_candidates(ROOT);parent_vocab=json.loads((ROOT/'training/reports/observed-progress-v191-protocol.json').read_text());vocab=make_vocab(parent_vocab,train)
 for line in train+[dev]:prepare_line(line,vocab)
 assert all(all(v.all() for k,v in line['batch'].items() if k in ('label_mask','onset_mask')) for line in train)
 works={}
 for i,line in enumerate(train):works.setdefault(line['work'],[]).append(i)
 assert len(works)==5;work_order=sorted(works)
 cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];folder=ROOT/'training/research-archives/studio-short-context-v197';folder.mkdir(exist_ok=True)
 protocol=dict(date='2026-11-19',seeds=[17,29],arms=['full_history','mixed_history'],updates_per_run=128,batch_size=60,learning_rate=.0003,window_lengths=list(LENGTHS),train_candidate_sha256=admission['candidate_sha256'],admitted_train_groups=sorted({x['group'] for x in train}),train_works=work_order,train_positions=sum(len(x['targets']) for x in train),development_group=dev['group'],development_positions=len(dev['targets']),parents={str(s):sha(ROOT/f'training/research-archives/observed-progress-v191/control-{s}-2304.pt') for s in (17,29)},vocab=vocab,source='Explicit v196 admission after shared-encoder/future-causality/source-hash review; only existing Public Domain TRAIN groups. Grieg/dev/protected groups excluded. MIDI tick targets; no source grace/tie tags inserted into observations.',design='Both arms exactsame sourcequeryIDs,initial expanded model weights,fresh AdamW,60queries/update(12perwork),clip1. Control all full histories. Treatment first6perworkfull and last6genuine contiguous observed suffixes,lengthuniform1/2/3/4/8/16/32 capped by available actual history. Short state reconstructed independently from source prefix,never sliced full-source state. No generated-history successor labels,repetition weights,negative exits,caps/reranking/forced changes. MIDIrolealwaysnormal matching runtime task. All timing categories derived only from TRAIN,shared acrossarms. Old head prefix copied,new rowszero. Fixedfinal128 updates/bothseeds; not novelty claim versus historical v140suffix work.',gates=dict(required_each_seed=True,all_12_sketches_complete24=True,zero_same8_and_alternating8=True,no_new_same4_or_constant_interval8_or_same_direction12_vs_control=True,dev_lengths=[3,4],dev_pitch_CE_not_worse_than_control=True,dev_pitch_accuracy_max_drop=.02,dev_duration_and_onset_accuracy_max_drop=.02,source_pitch_repeat_and_change_accuracy_max_drop=.02,interpretation='Pilot screens only; even pass is not broad style/listening certification. Failure is not effective training and never promoted. Comparators share MIDI observation/timing vocab,not identical to installed score-interface parents.'),installed=False)
 pp=ROOT/'training/reports/studio-short-context-v197-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:write(pp,protocol)
 results=[]
 for seed in protocol['seeds']:
  torch.manual_seed(seed+197000);template=ObservedProgressModel(len(vocab['durations']),len(vocab['waits']),len(vocab['deltas']),False);original=torch.load(ROOT/f'training/research-archives/observed-progress-v191/control-{seed}-2304.pt',weights_only=False);template.load_state_dict(expand_state(original['model'],template));generator=torch.Generator().manual_seed(seed+197000);schedule=[]
  for _ in range(128):
   request=[]
   for work in work_order:
    pool=works[work];index=pool[int(torch.randint(len(pool),(1,),generator=generator))];ids=torch.randint(len(train[index]['targets']),(12,),generator=generator).tolist();lengths=[LENGTHS[k] for k in torch.randint(len(LENGTHS),(6,),generator=generator).tolist()];request.append((index,ids,lengths))
   schedule.append(request)
  initial=dict(source=source_scores(template,train),development=dev_scores(template,dev),sketches=sketch_rollouts(template,cases,vocab))
  for arm in protocol['arms']:
   name=f'{arm}-{seed}';resultfile=folder/(name+'.json')
   if resultfile.exists():results.append(json.loads(resultfile.read_text()));continue
   model=copy.deepcopy(template);opt=torch.optim.AdamW(model.parameters(),lr=.0003);start=0;curve=[];length_counts={}
   for step in (32,64,96,128):
    path=folder/f'{name}-{step}.pt'
    if path.exists():saved=torch.load(path,weights_only=False);model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);start=step;curve=saved['curve'];length_counts=saved['length_counts']
   for step in range(start,128):
    model.train();opt.zero_grad();loss=0
    for index,ids,lengths in schedule[step]:
     line=train[index]
     if arm=='full_history':z=model.queries(line['seq'],ids,line['metadata'])
     else:
      full=model.queries(line['seq'],ids[:6],line['metadata']);short=short_query(model,line,ids[6:],lengths);z=[torch.cat((a,b)) for a,b in zip(full,short)]
      for i,length in zip(ids[6:],lengths):
       achieved=min(i+1,length);length_counts[str(achieved)]=length_counts.get(str(achieved),0)+1
     loss=loss+onset_attack_loss(z,labels_for(line,ids))/5
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
    loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    if (step+1)%32==0:
     curve.append(dict(update=step+1,loss=float(loss.detach()),gradient_norm_before_clip=float(norm)));path=folder/f'{name}-{step+1}.pt';tmp=path.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),updates=step+1,curve=curve,length_counts=length_counts),tmp);tmp.replace(path);print(name,curve[-1],flush=True)
   model.eval();final=dict(source=source_scores(model,train),development=dev_scores(model,dev),sketches=sketch_rollouts(model,cases,vocab));result=dict(seed=seed,arm=arm,new_updates=128,initial=initial,final=final,curve=curve,achieved_short_history_lengths=length_counts,checkpoint_sha256=sha(folder/f'{name}-128.pt'),parameter_count=sum(p.numel() for p in model.parameters()));write(resultfile,result);results.append(result);print('FINISHED',name,'source',final['source'],flush=True)
 write(rp,dict(complete=True,new_optimizer_updates=sum(x['new_updates'] for x in results),protocol_sha256=sha(pp),results=results,promoted=False,installed=False,music_quality_verified=False));print('COMPLETE:512 actual optimizer updates; gates not presumed passed',flush=True)
if __name__=='__main__':main()
