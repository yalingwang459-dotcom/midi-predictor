#!/usr/bin/env python3
"""Same source queries and zero-expanded parents: observed-count cue versus zero."""
import copy,gzip,importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.observed_attack_progress import ObservedProgressModel,expand_progress_parent
def helper():
 s=importlib.util.spec_from_file_location('parent189',ROOT/'scripts/train-aba-replay-v189.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def data():return helper().data()
def main():
 torch.set_num_threads(1);parent=helper();writer=parent.helper().helper();folder=ROOT/'training/research-archives/observed-progress-v191';folder.mkdir(exist_ok=True);rp=ROOT/'training/reports/observed-progress-v191.json'
 if rp.exists() and json.loads(rp.read_text())['complete']:print('Already complete;0newupdates');return
 proof=json.loads((ROOT/'training/reports/observed-progress-v190.json').read_text());assert proof['complete'] and proof['source_positions_checked']==5265
 h,lines,vocab,deltas,events,trace=data();pp=ROOT/'training/reports/observed-progress-v191-protocol.json'
 protocol=dict(date='2026-11-15',seeds=[17,29],arms=['control','observed_count'],from_step=2048,to_step=2304,updates_per_run=256,batch_size=64,durations=vocab['durations'],waits=vocab['waits'],deltas=deltas,parents={str(s):writer.sha(ROOT/f'training/research-archives/four-work-v187/four_works-{s}-2048.pt') for s in (17,29)},proof_sha256=writer.sha(ROOT/'training/reports/observed-progress-v190.json'),split_protocol_sha256=writer.sha(ROOT/'training/reports/cross-composer-v186-protocol.json'),
  comparison='Both arms same36input48hiddenGRU, one zero-padded input column/AdamW moments from35input v187parent. Exactsamev189uniform queryIDs (16perwork),labels,loss,clip,optimizer,RNG and256updates*64queries. TreatmentCURRENTquerycol35=log1p(preceding observed attack count); controlcol35=0. Completed-past col35zeroalways. Current future tied total cols31:33hidden; current visible first-head/tie33:35retained in botharms. Counts relative to supplied history start,including real grace attacks,excluding ties/rest heads. No total length/end/phrase labels, repeat thresholds or output rules.',
  scope='Four-workTRAINsandbox,GriegOp5prospective development excluded,existingreservedsets unchanged. Existing memory may already encode progress; cue does not prove missing memory. Index can correlate with source position/work and memorize progress,so source fit alone insufficient. No ABA oversampling/negative labels/generated-source successors or runtime repair; fixedfinalcheckpoint,no selection of good seed. Priorv189replay deterioration avoided by using common pre-replay v187parents.',installed=False)
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:writer.write(pp,protocol)
 results=[]
 for seed in protocol['seeds']:
  original=torch.load(ROOT/f'training/research-archives/four-work-v187/four_works-{seed}-2048.pt',weights_only=False);requests=parent.schedule(seed,lines)
  for arm in protocol['arms']:
   name=f'{arm}-{seed}';resultfile=folder/(name+'.json')
   if resultfile.exists():results.append(json.loads(resultfile.read_text()));continue
   model=ObservedProgressModel(len(vocab['durations']),len(vocab['waits']),len(deltas),arm=='observed_count');saved=expand_progress_parent(original,model)
   for at in (2176,2304):
    path=folder/(name+f'-{at}.pt')
    if path.exists():saved=torch.load(path,weights_only=False)
   model.load_state_dict(saved['model']);opt=torch.optim.AdamW(model.parameters(),lr=.001);opt.load_state_dict(copy.deepcopy(saved['optimizer']));torch.set_rng_state(saved['rng']);start=saved['step']-2048;curve=saved['curve'] if start else [dict(step=2048,metrics=parent.metrics(model,lines))]
   for step,request in enumerate(requests[start:],start):
    model.train();opt.zero_grad();loss=parent.loss_for(model,'uniform',lines,request);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    if step+1 in (128,256):
     at=2048+step+1;curve.append(dict(step=at,metrics=parent.metrics(model,lines)));dest=folder/(name+f'-{at}.pt');tmp=dest.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),curve=curve,step=at),tmp);tmp.replace(dest);print(name,at,curve[-1],flush=True)
   model.eval();raw,summary=h.feedback(model,lines[0]['rows'],vocab,deltas,events,trace);path=folder/(name+'-feedback.json.gz');path.write_bytes(gzip.compress(json.dumps(raw,separators=(',',':')).encode(),mtime=0));result=dict(arm=arm,seed=seed,curve=curve,op50_reused_feedback=summary,progress_column_norm=float(model.rnn.weight_ih_l0[:,35].detach().norm()),feedback_sha256=writer.sha(path),checkpoint_sha256=writer.sha(folder/(name+'-2304.pt')));writer.write(resultfile,result);results.append(result)
 writer.write(rp,dict(complete=True,new_optimizer_updates=1024,protocol_sha256=writer.sha(pp),results=results,promoted=False,installed=False));print('Complete;1024newupdates;no promotion',flush=True)
if __name__=='__main__':main()
