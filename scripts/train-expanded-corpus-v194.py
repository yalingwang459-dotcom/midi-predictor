#!/usr/bin/env python3
"""Four versus eight actual works; shared expanded TRAIN-only timing classes."""
import copy,gzip,hashlib,importlib.util,json,sys
from pathlib import Path
import torch
from torch.nn import functional as F
from fractions import Fraction as Q
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.observed_attack_progress import ObservedProgressModel
from training.expanded_training_data import admit_sources,shared_vocab,tensorize,expand_state
from training.attack_onset_delta import onset_attack_loss
from training.visible_current_note import visible_history,visible_vector
from training.persistent_attack_memory import completed_features

def load(name,p):
 s=importlib.util.spec_from_file_location(name,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,obj):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(p)
def dev_scores(model,dev,vocab,deltas):
 history=visible_history(dev['raw_events']);n=len(dev['rows']);seq=completed_features(history[:n]);meta=torch.tensor([visible_vector(e) for e in history[:n]])
 model.eval()
 with torch.no_grad():z=model.queries(seq,list(range(n)),meta)
 out=[]
 for k,field,classes in [(0,'pitch',None),(2,'notated_total_tied_duration_quarters',vocab['durations']),(3,'intervening_notated_silence_quarters',vocab['waits']),(4,'next_attack_onset_delta_quarters',deltas)]:
  indices=[];labels=[];unknown={}
  for i,row in enumerate(dev['rows']):
   if k==0:label=row['target']['pitch']-history[i]['pitch']+127
   else:
    value=row['target'][field] if k==2 else None if row['target_timing'] is None else row['target_timing'][field]
    if value is None:continue
    if Q(value) not in list(map(Q,classes)):unknown[str(Q(value))]=unknown.get(str(Q(value)),0)+1;continue
    label=list(map(Q,classes)).index(Q(value))
   indices.append(i);labels.append(label)
  labels=torch.tensor(labels);logits=z[k][indices]
  out.append(dict(head=k,covered=len(indices),total=n,accuracy=float((logits.argmax(-1)==labels).float().mean()),cross_entropy=float(F.cross_entropy(logits,labels)),unknown_categories=unknown))
 return out

def main():
 rp=ROOT/'training/reports/expanded-corpus-v194.json'
 if rp.exists() and json.loads(rp.read_text()).get('complete'):print('Already complete;0 new optimizer updates');return
 torch.set_num_threads(1);old=load('base191','scripts/train-observed-progress-v191.py');feedback=load('feedback192','scripts/train-causal-phrase-v192.py');writer=old.helper().helper().helper();_,original,vocab,deltas,_,_=old.data()
 prep=json.loads((ROOT/'training/reports/expanded-sources-v193.json').read_text());pp193=ROOT/'training/reports/expanded-sources-v193-protocol.json';assert prep['complete'] and prep['optimizer_updates']==0 and prep['protocol_sha256']==sha(pp193)
 candidate=ROOT/'training/research-archives/expanded-sources-v193/candidates.json.gz';assert sha(candidate)==prep['candidate_sha256'];assert all(r['source']['edition_license']=='Public Domain' and r['named_whole_line_match'] and r['melody_midi_pitch_order_exact'] for r in prep['evidence'])
 extra=admit_sources(json.loads(gzip.decompress(candidate.read_bytes())),set(json.loads(pp193.read_text())['protected_groups']));vocab,deltas=shared_vocab(vocab,deltas,extra);lines=tensorize(original+extra,vocab,deltas);assert len(lines)==11
 dev=next(x for x in json.loads(gzip.decompress((ROOT/'training/research-archives/cross-composer-v186/candidates.json.gz').read_bytes())) if x['split']=='development');assert dev['group'] not in {x['group'] for x in extra}
 folder=ROOT/'training/research-archives/expanded-corpus-v194';folder.mkdir(exist_ok=True)
 protocol=dict(date='2026-11-16',seeds=[17,29],arms=['four_works','eight_works'],updates_per_run=128,batch_size=64,learning_rate=.0003,parents={str(s):sha(ROOT/f'training/research-archives/observed-progress-v191/control-{s}-2304.pt') for s in (17,29)},source_proof_sha256=sha(ROOT/'training/reports/expanded-sources-v193.json'),candidate_sha256=sha(candidate),durations=vocab['durations'],waits=vocab['waits'],deltas=deltas,old_queries=sum(len(x['rows']) for x in original),additional_queries=sum(len(x['rows']) for x in extra),additional_groups=sorted({x['group'] for x in extra}),allocation='Four work balanced control:16queries each Op50/BWV1013/Quantz/Foster. Eight work treatment:8queries each old work +8each three Playford melodies and PurcellColdSong. Bach movement sampled uniformly. Original common8queryIDs per work shared. Equal64query/update budgets; new works replace half old work exposure. All three Playford tunes same TRAIN collection; Purcell whole opera TRAIN. Separate historical development and all protected families remain excluded.',comparison='Same v191 control parent36input48GRU,no auxiliary losses, fresh AdamW in both arms. Both arms receive identical expanded timing categories derived ONLY from additional TRAIN data. Prefix rows of old heads copied exactly; appended class rows zero-initialized in both arms. Current inference architecture unchanged except needed timing head category counts. Fixedfinal128 updates per run, bothseeds retained; no output repairs/caps/negative repeats/seed choice/retrieval. New melodies are historicallyTRAINcandidates, not newly collected blind works; not broad cross-style proof.',installed=False)
 pp=ROOT/'training/reports/expanded-corpus-v194-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:write(pp,protocol)
 results=[]
 for seed in (17,29):
  torch.manual_seed(seed+194000);model=ObservedProgressModel(len(vocab['durations']),len(vocab['waits']),len(deltas),False);parent=torch.load(ROOT/f'training/research-archives/observed-progress-v191/control-{seed}-2304.pt',weights_only=False);model.load_state_dict(expand_state(parent['model'],model));template=copy.deepcopy(model)
  rng=torch.Generator().manual_seed(seed+194000);schedule=[]
  for _ in range(128):
   indices=[0,int(torch.randint(1,5,(1,),generator=rng)),5,6];shared=[(i,torch.randint(len(lines[i]['rows']),(8,),generator=rng).tolist()) for i in indices];more=[(i,torch.randint(len(lines[i]['rows']),(8,),generator=rng).tolist()) for i in indices];new=[(i,torch.randint(len(lines[i]['rows']),(8,),generator=rng).tolist()) for i in range(7,11)];schedule.append((shared+more,shared+new))
  initial=dict(source=writer.metrics(template,lines),development=dev_scores(template,dev,vocab,deltas));baseline=feedback.rollouts(template,lines,vocab,deltas)
  for arm_index,arm in enumerate(protocol['arms']):
   name=f'{arm}-{seed}';resultfile=folder/(name+'.json')
   if resultfile.exists():results.append(json.loads(resultfile.read_text()));continue
   model=copy.deepcopy(template);opt=torch.optim.AdamW(model.parameters(),lr=.0003);start=0;curve=[]
   for step in (32,64,96,128):
    path=folder/f'{name}-{step}.pt'
    if path.exists():saved=torch.load(path,weights_only=False);model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);start=step;curve=saved['curve']
   for step in range(start,128):
    model.train();opt.zero_grad();loss=0
    for index,ids in schedule[step][arm_index]:loss=loss+onset_attack_loss(writer.query(model,lines[index],ids),writer.labels(lines[index],ids))/8
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    if (step+1)%32==0:
     curve.append(dict(update=step+1,loss=float(loss.detach())));dest=folder/f'{name}-{step+1}.pt';tmp=dest.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),curve=curve,updates=step+1),tmp);tmp.replace(dest);print(name,curve[-1],flush=True)
   model.eval();raw=folder/(name+'-rollouts.json.gz');raw.write_bytes(gzip.compress(json.dumps(dict(before=baseline,after=feedback.rollouts(model,lines,vocab,deltas)),separators=(',',':')).encode(),mtime=0))
   result=dict(seed=seed,arm=arm,actual_updates=128,initial=initial,final_source=writer.metrics(model,lines),final_development=dev_scores(model,dev,vocab,deltas),curve=curve,checkpoint_sha256=sha(folder/f'{name}-128.pt'),rollout_sha256=sha(raw));write(resultfile,result);results.append(result);print('FINISHED',name,result['final_development'][0],flush=True)
 write(rp,dict(complete=True,new_optimizer_updates=sum(x['actual_updates'] for x in results),protocol_sha256=sha(pp),results=results,promoted=False,installed=False,music_quality_verified=False));print('COMPLETE:512 actual updates; no deployment',flush=True)
if __name__=='__main__':main()
