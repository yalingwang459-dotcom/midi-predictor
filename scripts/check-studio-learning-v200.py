#!/usr/bin/env python3
"""Fixed TRAIN-only memorization sanity check, never a release candidate."""
import copy,json,sys,tarfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import load_candidates,prepare_line,short_query,labels_for,sha
from training.capacity_studio_model import CapacityStudioModel
from training.attack_onset_delta import onset_attack_loss

def main():
 torch.set_num_threads(1);folder=ROOT/'training/research-archives/studio-learning-v200';folder.mkdir(exist_ok=True);rp=ROOT/'training/reports/studio-learning-v200.json'
 if rp.exists():raise RuntimeError('Recorded experiment exists; do not silently rerun')
 train,_,_=load_candidates(ROOT);vocab=json.loads((ROOT/'training/reports/studio-capacity-v198-protocol.json').read_text())['vocab'];samples=[]
 for line in train:prepare_line(line,vocab)
 for index,line in enumerate(train):
  for pos in (len(line['targets'])//3,2*len(line['targets'])//3):samples.append(dict(line=index,index=pos,length=4))
 protocol=dict(updates_per_seed=256,seeds=[17,29],samples=samples,source='v196 TRAIN only; two fixed positions per line,16total',learning_rate=.003,optimizer='AdamW',loss='unchanged onset_attack_loss; no fabricated generated targets',sanity_pass='Final pitch argmax must equal all16 real targets for BOTHseeds',scope='Memorization sanity only, no generalization or music acceptance',parents={str(s):sha(ROOT/f'training/research-archives/studio-capacity-v198/control48-{s}-64.pt') for s in (17,29)},vocab=vocab)
 pp=ROOT/'training/reports/studio-learning-v200-protocol.json';assert not pp.exists();pp.write_text(json.dumps(protocol,indent=2)+'\n');runs=[]
 for seed in (17,29):
  torch.manual_seed(seed);model=CapacityStudioModel(len(vocab['durations']),len(vocab['waits']),len(vocab['deltas']),48);model.load_state_dict(torch.load(ROOT/f'training/research-archives/studio-capacity-v198/control48-{seed}-64.pt',weights_only=False)['model']);opt=torch.optim.AdamW(model.parameters(),lr=.003)
  def batch():
   zz=[];bb=[]
   for s in samples:
    line=train[s['line']];zz.append(short_query(model,line,[s['index']],[4]));bb.append(labels_for(line,[s['index']]))
   return [torch.cat([z[k] for z in zz]) for k in range(5)],{k:torch.cat([b[k] for b in bb]) for k in bb[0]}
  def score():
   model.eval()
   with torch.no_grad():
    z,b=batch();truth=b['labels'][:,0];pred=z[0].argmax(-1)
    return dict(pitch_correct=int((truth==pred).sum()),positions=len(samples),loss=float(onset_attack_loss(z,b)),truth_intervals=(truth-127).tolist(),predicted_intervals=(pred-127).tolist())
  initial=score();curve=[]
  for step in range(256):
   model.train();opt.zero_grad();z,b=batch();loss=onset_attack_loss(z,b);assert torch.isfinite(loss);loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
   if (step+1)%64==0:curve.append(dict(update=step+1,loss=float(loss.detach()),gradient_norm=float(norm)));print(seed,curve[-1],flush=True)
  final=score();path=folder/f'sanity-{seed}-256.pt';torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),updates=256,protocol_sha256=sha(pp)),path);assert all(int(v['step'])==256 for v in opt.state.values());runs.append(dict(seed=seed,initial=initial,final=final,curve=curve,checkpoint_sha256=sha(path),passed=final['pitch_correct']==16))
 archive=folder/'recoverable-v200.tar.gz'
 with tarfile.open(archive,'w:gz') as f:
  for p in folder.glob('*.pt'):f.add(p,arcname=p.name)
  f.add(pp,arcname=pp.name)
 report=dict(protocol_sha256=sha(pp),new_optimizer_updates=512,runs=runs,sanity_passed=all(r['passed'] for r in runs),archive_sha256=sha(archive),music_quality_verified=False,promoted=False,installed=False,interpretation='Ability to memorize16TRAINqueries only. This does not resolve loops or establish effective composition training.');rp.write_text(json.dumps(report,indent=2)+'\n');print('COMPLETE',report['sanity_passed'],flush=True)
if __name__=='__main__':main()
