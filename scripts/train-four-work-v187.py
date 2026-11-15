#!/usr/bin/env python3
"""Matched two/four-work continuation; frozen Grieg development never optimized."""
import copy,gzip,importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.visible_current_note import VisibleCurrentModel,visible_history,visible_vector
from training.persistent_attack_memory import completed_features
from training.attack_candidate_batch import candidate_batch
from training.attack_onset_delta import add_onset_labels,onset_attack_loss

def helper():
 s=importlib.util.spec_from_file_location('parent185',ROOT/'scripts/train-cross-work-v185.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def data():
 m=helper();h,lines,vocab,deltas,events,trace=m.data();split=json.loads((ROOT/'training/reports/cross-composer-v186-protocol.json').read_text())
 extra=json.loads(gzip.decompress((ROOT/'training/research-archives/cross-composer-v186/candidates.json.gz').read_bytes()))
 for line in extra:
  if line['split']=='development':
   assert line['group'] in split['development_groups'];continue
  assert line['split']=='train_candidate' and line['group'] in split['train_groups'] and line['group'] not in split['development_groups']
  history=visible_history(line['raw_events']);n=len(line['rows']);assert len(history)==n+1
  line['seq']=completed_features(history[:n]);line['metadata']=torch.tensor([visible_vector(e) for e in history[:n]])
  line['batch']=add_onset_labels(candidate_batch(line['rows'],vocab['durations'],vocab['waits']),line['rows'],deltas);lines.append(line)
 assert len(lines)==7 and [x['work'] for x in lines[5:]]==['QuantzJJ:Allegro:GieddesI17','FosterSC:SlumberMyDarling']
 return h,lines,vocab,deltas,events,trace
def schedule(seed,lines):
 g=torch.Generator().manual_seed(seed+187000);out=[]
 for _ in range(256):
  op=torch.randint(len(lines[0]['rows']),(32,),generator=g).tolist();bach_line=int(torch.randint(1,5,(1,),generator=g));bach=torch.randint(len(lines[bach_line]['rows']),(32,),generator=g).tolist()
  quantz=torch.randint(len(lines[5]['rows']),(16,),generator=g).tolist();foster=torch.randint(len(lines[6]['rows']),(16,),generator=g).tolist();out.append((op,bach_line,bach,quantz,foster))
 return out
def loss_for(model,arm,lines,request):
 m=helper();op,index,bach,quantz,foster=request
 requests=[(0,op),(index,bach)] if arm=='two_works' else [(0,op[:16]),(index,bach[:16]),(5,quantz),(6,foster)]
 return sum(onset_attack_loss(m.query(model,lines[i],ids),m.labels(lines[i],ids))/len(requests) for i,ids in requests)
def main():
 torch.set_num_threads(1);m=helper();folder=ROOT/'training/research-archives/four-work-v187';folder.mkdir(exist_ok=True);rp=ROOT/'training/reports/four-work-v187.json'
 if rp.exists() and json.loads(rp.read_text())['complete']:print('Already complete;0new updates');return
 h,lines,vocab,deltas,events,trace=data();pp=ROOT/'training/reports/four-work-v187-protocol.json'
 protocol=dict(date='2026-11-15',seeds=[17,29],arms=['two_works','four_works'],from_step=1792,to_step=2048,updates_per_run=256,batch_size=64,durations=vocab['durations'],waits=vocab['waits'],deltas=deltas,
  parent_sha256={str(s):m.sha(ROOT/f'training/research-archives/cross-work-v185/two_works-{s}-1792.pt') for s in (17,29)},split_protocol_sha256=m.sha(ROOT/'training/reports/cross-composer-v186-protocol.json'),additional_source_sha256=m.sha(ROOT/'training/research-archives/cross-composer-v186/candidates.json.gz'),
  allocation='Op50+Bach+Quantz+Foster TRAIN sandbox; all GriegOp5 development excluded. Historical research TRAIN reuse, not untouched evaluation. Four Bach movements one work. No original reserved set changes.',
  comparison='Same parent tensors/AdamW/RNG,unchanged heads/vocabulary/loss/clip,256updates*64queries. Control32Op50+32Bach; treatment16Op50+16Bach+16Quantz+16Foster. Uniform Bach movement; uniform positions with replacement; independent fixed sampler187000+seed. Equal step/query budget, not FLOPs or common-work exposure. No generated-history labels, output rules or promotion.',installed=False)
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:m.write(pp,protocol)
 results=[]
 for seed in protocol['seeds']:
  parent=torch.load(ROOT/f'training/research-archives/cross-work-v185/two_works-{seed}-1792.pt',weights_only=False);requests=schedule(seed,lines)
  for arm in protocol['arms']:
   name=f'{arm}-{seed}';resultfile=folder/(name+'.json')
   if resultfile.exists():results.append(json.loads(resultfile.read_text()));continue
   model=VisibleCurrentModel(len(vocab['durations']),len(vocab['waits']),len(deltas),True);saved=parent
   for at in (1920,2048):
    path=folder/(name+f'-{at}.pt')
    if path.exists():saved=torch.load(path,weights_only=False)
   model.load_state_dict(saved['model']);opt=torch.optim.AdamW(model.parameters(),lr=.001);opt.load_state_dict(copy.deepcopy(saved['optimizer']));torch.set_rng_state(saved['rng']);start=saved['step']-1792
   curve=saved['curve'] if start else [dict(step=1792,metrics=m.metrics(model,lines))]
   for step,request in enumerate(requests[start:],start):
    model.train();opt.zero_grad();loss=loss_for(model,arm,lines,request);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    if step+1 in (128,256):
     at=1792+step+1;curve.append(dict(step=at,metrics=m.metrics(model,lines)));dest=folder/(name+f'-{at}.pt');tmp=dest.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),curve=curve,step=at),tmp);tmp.replace(dest);print(name,at,curve[-1],flush=True)
   model.eval();raw,summary=h.feedback(model,lines[0]['rows'],vocab,deltas,events,trace);blob=gzip.compress(json.dumps(raw,separators=(',',':')).encode(),mtime=0);(folder/(name+'-feedback.json.gz')).write_bytes(blob)
   result=dict(seed=seed,arm=arm,curve=curve,op50_reused_feedback=summary,feedback_sha256=m.sha(folder/(name+'-feedback.json.gz')),checkpoint_sha256=m.sha(folder/(name+'-2048.pt')));m.write(resultfile,result);results.append(result)
 m.write(rp,dict(complete=True,new_optimizer_updates=1024,protocol_sha256=m.sha(pp),results=results,promoted=False,installed=False));print('Complete;1024newupdates;no promotion',flush=True)
if __name__=='__main__':main()
