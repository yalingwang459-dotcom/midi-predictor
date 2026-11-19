#!/usr/bin/env python3
"""Capacity-only continuation from both fixed v197mixed parents, no seed choice."""
import copy,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import LENGTHS,sha,load_candidates,make_vocab,prepare_line,labels_for,short_query,source_scores,dev_scores,sketch_rollouts
from training.capacity_studio_model import CapacityStudioModel,grow_state
from training.attack_onset_delta import onset_attack_loss

def write(p,r):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(r,indent=2)+'\n');t.replace(p)
def main():
 rp=ROOT/'training/reports/studio-capacity-v198.json'
 if rp.exists() and json.loads(rp.read_text()).get('complete'):print('Already complete;0newupdates');return
 torch.set_num_threads(1);old=json.loads((ROOT/'training/reports/studio-short-context-v197-protocol.json').read_text());train,dev,_=load_candidates(ROOT);vocab=old['vocab']
 for line in train+[dev]:prepare_line(line,vocab)
 works={}
 for i,line in enumerate(train):works.setdefault(line['work'],[]).append(i)
 cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];folder=ROOT/'training/research-archives/studio-capacity-v198';folder.mkdir(exist_ok=True)
 protocol=dict(date='2026-11-19',seeds=[17,29],arms=dict(control48=48,grown128=128),updates_per_run=64,batch_size=60,learning_rate=.0003,vocab=vocab,parents={str(s):sha(ROOT/f'training/research-archives/studio-short-context-v197/mixed_history-{s}-128.pt') for s in (17,29)},source_protocol_sha256=sha(ROOT/'training/reports/studio-short-context-v197-protocol.json'),gates={**old['gates'],'strict_technical_benefit':'Resolve at least one failed control sketch OR improve short-dev pitch CE by>=0.02; identical results not effective.'},design='Same v197 mixed-history parent per seed, data/task/sourceIDs/60querybatch/short-length schedule/freshAdamW/clip1,64updates each. Control48 and grown128 keep old network initial outputs numerically equal. Copy oldGRUgate blocks into leading48units; old<-new recurrent links and new output columns start0, new units otherwise seeded random to allow learning. Both use same raw five-head argmax and exact MIDI encoder. No decoding/loop rules, labels, corpus or seed selection changed. Gates unchanged from failed v197 plus explicit stricter no-op benefit check. Fixedfinal64,bothseeds; not equivalent FLOPs.',installed=False)
 pp=ROOT/'training/reports/studio-capacity-v198-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:write(pp,protocol)
 results=[]
 for seed in (17,29):
  original=torch.load(ROOT/f'training/research-archives/studio-short-context-v197/mixed_history-{seed}-128.pt',weights_only=False);g=torch.Generator().manual_seed(seed+198000);schedule=[]
  for _ in range(64):
   req=[]
   for work in sorted(works):
    choices=works[work];index=choices[int(torch.randint(len(choices),(1,),generator=g))];ids=torch.randint(len(train[index]['targets']),(12,),generator=g).tolist();lengths=[LENGTHS[k] for k in torch.randint(len(LENGTHS),(6,),generator=g).tolist()];req.append((index,ids,lengths))
   schedule.append(req)
  reference=CapacityStudioModel(len(vocab['durations']),len(vocab['waits']),len(vocab['deltas']),48);reference.load_state_dict(original['model']);reference.eval()
  for arm,hidden in protocol['arms'].items():
   name=f'{arm}-{seed}';resultfile=folder/(name+'.json')
   if resultfile.exists():results.append(json.loads(resultfile.read_text()));continue
   torch.manual_seed(seed+198000);model=CapacityStudioModel(len(vocab['durations']),len(vocab['waits']),len(vocab['deltas']),hidden);model.load_state_dict(grow_state(original['model'],model));model.eval();checks=0
   with torch.no_grad():
    for line in train:
     ids=[0,len(line['targets'])//2,len(line['targets'])-1];a=reference.queries(line['seq'],ids,line['metadata']);b=model.queries(line['seq'],ids,line['metadata'])
     for x,y in zip(a,b):torch.testing.assert_close(x,y,rtol=1e-5,atol=1e-5);assert torch.equal(x.argmax(-1),y.argmax(-1))
     checks+=len(ids)
   initial=dict(source=source_scores(model,train),development=dev_scores(model,dev),sketches=sketch_rollouts(model,cases,vocab));opt=torch.optim.AdamW(model.parameters(),lr=.0003);curve=[];start=0
   for step in (32,64):
    path=folder/f'{name}-{step}.pt'
    if path.exists():saved=torch.load(path,weights_only=False);model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);curve=saved['curve'];start=step
   for step in range(start,64):
    model.train();opt.zero_grad();loss=0
    for index,ids,lengths in schedule[step]:
     line=train[index];a=model.queries(line['seq'],ids[:6],line['metadata']);b=short_query(model,line,ids[6:],lengths);z=[torch.cat((x,y)) for x,y in zip(a,b)];loss=loss+onset_attack_loss(z,labels_for(line,ids))/5
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
    loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    if (step+1)%32==0:
     curve.append(dict(update=step+1,loss=float(loss.detach()),gradient_norm_before_clip=float(norm)));path=folder/f'{name}-{step+1}.pt';tmp=path.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),updates=step+1,hidden=hidden,curve=curve),tmp);tmp.replace(path);print(name,curve[-1],flush=True)
   model.eval();final=dict(source=source_scores(model,train),development=dev_scores(model,dev),sketches=sketch_rollouts(model,cases,vocab));result=dict(seed=seed,arm=arm,hidden=hidden,new_updates=64,initial_equivalence_queries=checks,initial=initial,final=final,curve=curve,checkpoint_sha256=sha(folder/f'{name}-64.pt'),parameter_count=sum(p.numel() for p in model.parameters()));write(resultfile,result);results.append(result);print('FINISHED',name,'source',final['source'],flush=True)
 write(rp,dict(complete=True,new_optimizer_updates=sum(x['new_updates'] for x in results),protocol_sha256=sha(pp),results=results,installed=False,promoted=False,music_quality_verified=False));print('COMPLETE:256actualupdates; effectiveness not presumed',flush=True)
if __name__=='__main__':main()
