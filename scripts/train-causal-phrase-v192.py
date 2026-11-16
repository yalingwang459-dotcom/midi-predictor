#!/usr/bin/env python3
"""Bounded matched continuation, current causal inputs; genuine TRAIN lookahead labels only."""
import copy,gzip,hashlib,importlib.util,json,sys,time
from pathlib import Path
from fractions import Fraction as Q
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.causal_phrase_auxiliary import CausalPhraseModel,future_targets,auxiliary_loss
from training.observed_attack_progress import ObservedProgressModel
from training.visible_current_note import visible_history,visible_vector
from training.persistent_attack_memory import completed_features
from training.attack_onset_delta import onset_attack_loss,decode_onset_candidate
from training.past_duration_timeline import append_duration_generated

def load(name,file):
 s=importlib.util.spec_from_file_location(name,ROOT/file);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,value):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(p)
def loop_stats(p):
 same=max([1]+[next((j-i for j in range(i+1,len(p)) if p[j]!=p[i]),len(p)-i) for i in range(len(p))]) if p else 0
 aba=any(len(set(p[i:i+8]))==2 and all(p[j]==p[j-2] for j in range(i+2,i+8)) for i in range(len(p)-7))
 return dict(same_pitch_run=same,alternating8=aba)
def rollouts(model,lines,vocab,deltas):
 out=[];model.eval()
 with torch.no_grad():
  for line in lines:
   source=visible_history(line['raw_events']);n=len(line['rows'])
   for index in sorted(set([0,n//4,n//2,max(0,n-17)])):
    cache,z=model.cache_init(source[:index+1]);generated=[];stop='completed';events=[]
    for _ in range(48):
     e=cache['event'];classes=[int(h[0].argmax()) for h in z]
     try:candidate=decode_onset_candidate(classes,dict(pitch=e['pitch'],is_grace=e['role']=='grace_attack',pending_tie=True,onset_quarters=e['onset_quarters']),vocab['durations'],vocab['waits'],deltas)
     except ValueError as error:stop=str(error);break
     if candidate['onset_quarters'] is None:stop='unsupported_grace_timing';break
     event=append_duration_generated([e],candidate)[-1];event.update(visible_local_duration_quarters=candidate['notated_duration_quarters'],visible_outgoing_tie=False)
     cache,z=model.cache_advance(cache,event);generated.append(candidate['pitch']);events.append(candidate)
    out.append(dict(line=line['line'],index=index,pitches=generated,events=events,stop=stop,**loop_stats(generated)))
 return out
def dev_metrics(model,dev):
 history=visible_history(dev['raw_events']);n=len(dev['rows']);seq=completed_features(history[:n]);metadata=torch.tensor([visible_vector(e) for e in history[:n]])
 labels=torch.tensor([r['target']['pitch']-history[i]['pitch']+127 for i,r in enumerate(dev['rows'])])
 with torch.no_grad():z=model.queries(seq,list(range(n)),metadata)[0]
 return dict(rows=n,pitch_accuracy=float((z.argmax(-1)==labels).float().mean()),pitch_cross_entropy=float(F.cross_entropy(z,labels)))
def main():
 report_path=ROOT/'training/reports/causal-phrase-v192.json'
 if report_path.exists() and json.loads(report_path.read_text()).get('complete'):
  print('Already complete; 0 new optimizer updates');return
 torch.set_num_threads(1);base=load('base191','scripts/train-observed-progress-v191.py');parent=base.helper();writer=parent.helper().helper();_,lines,vocab,deltas,_,_=base.data()
 for line in lines:
  history=visible_history(line['raw_events']);assert len(history)==len(line['rows'])+1
  assert all(row['target']['pitch']==history[i+1]['pitch'] for i,row in enumerate(line['rows']))
  line['future']=future_targets(history,len(line['rows']))
 candidate_path=ROOT/'training/research-archives/cross-composer-v186/candidates.json.gz'
 dev=next(x for x in json.loads(gzip.decompress(candidate_path.read_bytes())) if x['split']=='development')
 split=json.loads((ROOT/'training/reports/cross-composer-v186-protocol.json').read_text());assert dev['group'] in split['development_groups'] and dev['group'] not in split['train_groups']
 folder=ROOT/'training/research-archives/causal-phrase-v192';folder.mkdir(exist_ok=True)
 protocol=dict(date='2026-11-16',seeds=[17,29],arms=['ordinary','future_aux'],updates_per_run=128,batch_size=64,learning_rate=.0003,auxiliary_weight=.25,horizons=[2,4,8],parents={str(s):sha(ROOT/f'training/research-archives/observed-progress-v191/control-{s}-2304.pt') for s in (17,29)},source_lines=[dict(line=x['line'],queries=len(x['rows'])) for x in lines],development_file_sha256=sha(candidate_path),split_protocol_sha256=sha(ROOT/'training/reports/cross-composer-v186-protocol.json'),scope='Same four-work TRAIN; existing dev/reserved sets excluded from optimization. Same current causal input, matched auxiliary architecture in both arms, identical per-work source query IDs and initial tensors. Fresh identical AdamW in both arms. Actual future2/4/8pitch and log onset span used ONLY as TRAIN losses; no future input, invented successors, output constraints, repeat caps or best-seed choice. Replication/extension of v113 on v191 representation, not a novel proven cure. Fixed 128 final updates per run; no installing. Four-work coverage is small; this is NOT cross-style/musicity certification.')
 pp=ROOT/'training/reports/causal-phrase-v192-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:write(pp,protocol)
 results=[]
 for seed in protocol['seeds']:
  torch.manual_seed(seed+192000);template=CausalPhraseModel(len(vocab['durations']),len(vocab['waits']),len(deltas));original=torch.load(ROOT/f'training/research-archives/observed-progress-v191/control-{seed}-2304.pt',weights_only=False);state=template.state_dict();state.update(original['model']);template.load_state_dict(state)
  rng=torch.Generator().manual_seed(seed+192000);schedule=[]
  for _ in range(128):
   bach=int(torch.randint(1,5,(1,),generator=rng));schedule.append([(i,torch.randint(len(lines[i]['rows']),(16,),generator=rng).tolist()) for i in (0,bach,5,6)])
  baseline=writer.metrics(template,lines);baseline_dev=dev_metrics(template,dev);baseline_rollout=rollouts(template,lines,vocab,deltas)
  for arm in protocol['arms']:
   name=f'{arm}-{seed}';rp=folder/(name+'.json')
   if rp.exists():results.append(json.loads(rp.read_text()));continue
   model=copy.deepcopy(template);opt=torch.optim.AdamW(model.parameters(),lr=.0003);start=0;curve=[]
   for step in (32,64,96,128):
    path=folder/f'{name}-{step}.pt'
    if path.exists():saved=torch.load(path,weights_only=False);model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);start=step;curve=saved['curve']
   for step in range(start,128):
    model.train();opt.zero_grad();main=0;aux=0
    for index,ids in schedule[step]:
     line=lines[index];z,pitch,timing=model.training_queries(line['seq'],ids,line['metadata']);main=main+onset_attack_loss(z,writer.labels(line,ids))/4;aux=aux+auxiliary_loss(pitch,timing,line['future'],ids)/4
    loss=main+(.25*aux if arm=='future_aux' else 0)
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss; stopped')
    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    if (step+1)%32==0:
     curve.append(dict(update=step+1,main_loss=float(main.detach()),aux_loss=float(aux.detach())));path=folder/f'{name}-{step+1}.pt';tmp=path.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),curve=curve,updates=step+1),tmp);tmp.replace(path);print(name,curve[-1],flush=True)
   model.eval();core=ObservedProgressModel(len(vocab['durations']),len(vocab['waits']),len(deltas),False);core.load_state_dict(model.inference_state());core.eval()
   with torch.no_grad():
    for line in lines:
     ids=[0,len(line['rows'])//2,len(line['rows'])-1];a=model.queries(line['seq'],ids,line['metadata']);b=core.queries(line['seq'],ids,line['metadata']);assert all(torch.equal(x,y) for x,y in zip(a,b))
   final_rollout=rollouts(core,lines,vocab,deltas)
   raw=folder/(name+'-rollouts.json.gz');raw.write_bytes(gzip.compress(json.dumps(dict(before=baseline_rollout,after=final_rollout),separators=(',',':')).encode(),mtime=0))
   result=dict(seed=seed,arm=arm,new_updates=128,curve=curve,initial_source=baseline,final_source=writer.metrics(core,lines),initial_development=baseline_dev,final_development=dev_metrics(core,dev),rollout_file=str(raw.relative_to(ROOT)),checkpoint_sha256=sha(folder/f'{name}-128.pt'),core_parameter_count=sum(p.numel() for p in core.parameters()),inference_export_exact=True);write(rp,result);results.append(result);print('finished',name,result['final_development'],flush=True)
 report=dict(complete=True,new_optimizer_updates=sum(r['new_updates'] for r in results),protocol_sha256=sha(pp),results=results,promoted=False,installed=False,music_quality_verified=False)
 write(ROOT/'training/reports/causal-phrase-v192.json',report);print('COMPLETE:512 actual updates; no deployment',flush=True)
if __name__=='__main__':main()
