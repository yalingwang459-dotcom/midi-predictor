#!/usr/bin/env python3
"""Four-work matched ABA source replay replication; no exit-only labels or rules."""
import copy,gzip,importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.visible_current_note import VisibleCurrentModel
from training.attack_onset_delta import onset_attack_loss
def helper():
 s=importlib.util.spec_from_file_location('parent187',ROOT/'scripts/train-four-work-v187.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def data():return helper().data()
def pools(lines):
 out=[]
 for line in lines:
  p=line['seq']['pitch'].tolist();out.append([i for i in range(2,len(p)) if p[i]==p[i-2] and p[i]!=p[i-1]])
 assert sum(map(len,out))==876 and all(out)
 return out
def schedule(seed,lines):
 pool=pools(lines);g=torch.Generator().manual_seed(seed+189000);out=[]
 for _ in range(256):
  bach=int(torch.randint(1,5,(1,),generator=g));request=[]
  for index in (0,bach,5,6):
   common=torch.randint(len(lines[index]['rows']),(8,),generator=g).tolist();normal=torch.randint(len(lines[index]['rows']),(8,),generator=g).tolist();targeted=[pool[index][i] for i in torch.randint(len(pool[index]),(8,),generator=g).tolist()];request.append((index,common,normal,targeted))
  out.append(request)
 return out
def loss_for(model,arm,lines,request):
 m=helper().helper();loss=0
 for index,common,normal,targeted in request:
  ids=common+(normal if arm=='uniform' else targeted);loss=loss+onset_attack_loss(m.query(model,lines[index],ids),m.labels(lines[index],ids))/4
 return loss
def metrics(model,lines):
 m=helper().helper();out=dict(source=m.metrics(model,lines));exit_correct=exit_return=extend_correct=0
 with torch.no_grad():
  for line,ids in zip(lines,pools(lines)):
   z=m.query(model,line,ids)[0].argmax(-1).tolist();p=line['seq']['pitch'].tolist()
   for index,relative in zip(ids,z):
    actual=line['rows'][index]['target']['pitch'];pred=relative-127+p[index]
    if actual==p[index-1]:extend_correct+=pred==actual
    else:exit_correct+=pred==actual;exit_return+=pred==p[index-1]
 out.update(real_exit_exact_pitch=exit_correct,real_exit_wrongly_returning_B=exit_return,genuine_extension_exact_pitch=extend_correct);return out
def main():
 torch.set_num_threads(1);parent=helper();writer=parent.helper();folder=ROOT/'training/research-archives/aba-replay-v189';folder.mkdir(exist_ok=True);rp=ROOT/'training/reports/aba-replay-v189.json'
 if rp.exists() and json.loads(rp.read_text())['complete']:print('Already complete;0newupdates');return
 h,lines,vocab,deltas,events,trace=data();pp=ROOT/'training/reports/aba-replay-v189-protocol.json';pool=pools(lines)
 protocol=dict(date='2026-11-15',seeds=[17,29],arms=['uniform','aba_replay'],from_step=2048,to_step=2304,updates_per_run=256,batch_size=64,durations=vocab['durations'],waits=vocab['waits'],deltas=deltas,
  parents={str(s):writer.sha(ROOT/f'training/research-archives/four-work-v187/four_works-{s}-2048.pt') for s in (17,29)},split_protocol_sha256=writer.sha(ROOT/'training/reports/cross-composer-v186-protocol.json'),prior_repeat_replay_sha256=writer.sha(ROOT/'training/REPEAT-REPLAY-V125.md'),pool_indices={line['line']:ids for line,ids in zip(lines,pool)},pool_total=876,pool_exits=757,pool_genuine_extensions=119,
  comparison='Same parent model/AdamW/RNG,loss/clip/vocabulary,256updates*64queries and16queries per work/update. Botharms share8uniform positions per work; other8are independent uniform/fullwork control or uniform ALLsourceABA positions treatment. Uniform Bach movement shared. Pool selection uses observed three-pitch history only, never successor class or model output; natural extension/exit frequency retained,no quota. Equal per-work exposure/steps/querycount,not prefix tokens/FLOPs.',
  scope='Scoped replication of v125sampling logic on current causal representation and ABA rather than AAA failure. No claim of novel cure. All source histories/targets genuine; GriegOp5development and old reserved sets excluded. No generated-history source targets, negative loop labels, exit penalties, forced exits, caps, reranking,resampling or runtime correction. Fixedfinalcheckpoint,no selection of a good seed.',installed=False)
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:writer.write(pp,protocol)
 results=[]
 for seed in protocol['seeds']:
  original=torch.load(ROOT/f'training/research-archives/four-work-v187/four_works-{seed}-2048.pt',weights_only=False);requests=schedule(seed,lines)
  for arm in protocol['arms']:
   name=f'{arm}-{seed}';resultfile=folder/(name+'.json')
   if resultfile.exists():results.append(json.loads(resultfile.read_text()));continue
   model=VisibleCurrentModel(len(vocab['durations']),len(vocab['waits']),len(deltas),True);saved=original
   for at in (2176,2304):
    path=folder/(name+f'-{at}.pt')
    if path.exists():saved=torch.load(path,weights_only=False)
   model.load_state_dict(saved['model']);opt=torch.optim.AdamW(model.parameters(),lr=.001);opt.load_state_dict(copy.deepcopy(saved['optimizer']));torch.set_rng_state(saved['rng']);start=saved['step']-2048;curve=saved['curve'] if start else [dict(step=2048,metrics=metrics(model,lines))]
   for step,request in enumerate(requests[start:],start):
    model.train();opt.zero_grad();loss=loss_for(model,arm,lines,request);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    if step+1 in (128,256):
     at=2048+step+1;curve.append(dict(step=at,metrics=metrics(model,lines)));dest=folder/(name+f'-{at}.pt');tmp=dest.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),curve=curve,step=at),tmp);tmp.replace(dest);print(name,at,curve[-1],flush=True)
   model.eval();raw,summary=h.feedback(model,lines[0]['rows'],vocab,deltas,events,trace);path=folder/(name+'-feedback.json.gz');path.write_bytes(gzip.compress(json.dumps(raw,separators=(',',':')).encode(),mtime=0));result=dict(arm=arm,seed=seed,curve=curve,op50_reused_feedback=summary,feedback_sha256=writer.sha(path),checkpoint_sha256=writer.sha(folder/(name+'-2304.pt')));writer.write(resultfile,result);results.append(result)
 writer.write(rp,dict(complete=True,new_optimizer_updates=1024,protocol_sha256=writer.sha(pp),results=results,promoted=False,installed=False));print('Complete;1024newupdates;no promotion',flush=True)
if __name__=='__main__':main()
