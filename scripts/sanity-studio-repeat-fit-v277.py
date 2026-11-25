"""Deliberate TRAIN-context learnability sanity check, NOT a music model release."""
import json,gzip,sys,tarfile,hashlib,math
from pathlib import Path
from collections import defaultdict,Counter
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.relative_midi_model import RelativeMidiModel
from training.batched_midi_queries import prepare_history,query_histories
from training.midi_observation import midi_note_history,runtime_window_notes
from training.studio_task_learning import sha,sketch_rollouts

def write(p,r):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(r,indent=2)+'\n');tmp.replace(p)
def semantic_key(prepared):
 s=prepared['sequence'];ps=s['pitch'];known=s['timing'][:,1].bool();prev=torch.roll(ps,1);tokens=torch.where(known,ps-prev+127,torch.full_like(ps,255));timing=s['timing'].clone();timing[-1,-2:]=0;visible=timing.new_zeros((len(ps),2));visible[-1]=timing.new_tensor(prepared['visible']);x=torch.cat((tokens[:,None].float(),s['role'][:,None].float(),timing,visible),1).numpy().copy();x[x==0]=0
 return hashlib.sha256(str(x.shape).encode()+x.tobytes()).hexdigest()
def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-repeat-fit-v277.json'
 if rp.exists():print('Frozen completed sanity trial,0 new updates');return
 contexts=[];prepared=[];histories=[]
 for cohort,path in [('old','studio-expanded-v268/candidate-segments.json.gz'),('new','studio-corpus-v276/admitted-new-segments.json.gz')]:
  lines=json.loads(gzip.decompress((ROOT/'training/research-archives'/path).read_bytes()))
  for li,l in enumerate(lines):
   ps=[n['pitch'] for n in l['notes']]
   for i in range(3,len(ps)-1):
    if len(set(ps[i-3:i+1]))!=1:continue
    ns,_=runtime_window_notes(l['notes'],i,16,l['meter']);h=midi_note_history(ns,l['meter']);q=prepare_history(h);contexts.append(dict(cohort=cohort,line=li,position=i,kind='continue' if ps[i+1]==ps[i] else 'exit',target_interval=ps[i+1]-ps[i],input_sha256=semantic_key(q)));prepared.append(q);histories.append(h)
 assert len(contexts)==181;labels=torch.tensor([c['target_interval']+127 for c in contexts]);groups=defaultdict(list)
 for i,c in enumerate(contexts):groups[c['input_sha256']].append(i)
 ceiling=sum(max(Counter(int(labels[i]) for i in ids).values()) for ids in groups.values())/181;binary_ceiling=sum(max(Counter(int(labels[i]==127) for i in ids).values()) for ids in groups.values())/181
 base=json.loads((ROOT/'training/reports/studio-lieder-v276-protocol.json').read_text());v=base['vocab'];parents={str(s):ROOT/f'training/research-archives/studio-lieder-v276/expanded-{s}-1024.pt' for s in (17,29)};folder=ROOT/'training/research-archives/studio-repeat-fit-v277';folder.mkdir(exist_ok=True);pp=ROOT/'training/reports/studio-repeat-fit-v277-protocol.json';p=dict(date='2026-11-25',parents={k:sha(path) for k,path in parents.items()},vocab=v,seeds=[17,29],arms=['pitch_head_only','pitch_path'],updates_per_run=256,learning_rate=.001,batch_size=181,contexts=contexts,semantic_input_groups=len(groups),empirical_pitch_fit_ceiling=ceiling,empirical_repeat_change_ceiling=binary_ceiling,design='All181actual source repeated-suffix contexts with16observedprefix. Parentv276expanded, no source selection by predictions. Fullbatch181uniform pitchCEonly, freshAdamW0.001clip1,256fixedupdates, no shuffle/dropout. pitch_head_only freezes encoder and otherheads, pitch_path also trains shared embeddings+GRU; other4head weights always frozen. Same initial weights/source/targets/budget, different trainable functional capacity. No new input, outputrule, future annotation, repeat penalty, samplednegative or imposed turning point.',purpose='Diagnostic deliberate small-context overfit. Compare ability to fit actual source exits and legitimate continued repeats, not a deployable training recipe. Semantic-key majority ceiling is finite unweighted repeated-context table, not population correctness or sample-independent musical uniqueness. Prior v22binarycalibration/v23groupfirst/v101attention/v131prefixmemory failures retained; no newly claimed untouched mechanism.',optimizer_updates_planned=1024,installed=False,music_quality_verified=False)
 if pp.exists():assert json.loads(pp.read_text())==p
 else:write(pp,p)
 cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];runs=[]
 def score(m):
  m.eval()
  with torch.inference_mode():
   z=query_histories(m,prepared)[0];ys=z.argmax(-1);ds=[dict(context=i,target=int(t)-127,predicted=int(y)-127,p_repeat=float(pr)) for i,(t,y,pr) in enumerate(zip(labels,ys,z.softmax(-1)[:,127]))]
   return dict(pitch_ce=float(F.cross_entropy(z,labels)),pitch_accuracy=float((ys==labels).float().mean()),exit_exact=sum(c['kind']=='exit' and int(y)==int(t) for c,y,t in zip(contexts,ys,labels)),exit_wrongly_same=sum(c['kind']=='exit' and int(y)==127 for c,y in zip(contexts,ys)),continued_exact=sum(c['kind']=='continue' and int(y)==127 for c,y in zip(contexts,ys)),decisions=ds)
 for seed in p['seeds']:
  parent=torch.load(parents[str(seed)],weights_only=False)['model'];initial_ref=None
  for arm in p['arms']:
   result=folder/f'{arm}-{seed}.json'
   if result.exists():runs.append(json.loads(result.read_text()));continue
   torch.manual_seed(seed);m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(parent);initial=score(m)
   if initial_ref is None:initial_ref=initial
   else:assert initial==initial_ref
   for name,param in m.named_parameters():param.requires_grad_(name.startswith('heads.0.') or (arm=='pitch_path' and not name.startswith('heads.')))
   fixed={n:p.detach().clone() for n,p in m.named_parameters() if not p.requires_grad};opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.001);curve=[];path=folder/f'{arm}-{seed}-256.pt';start=0
   if path.exists():
    ck=torch.load(path,weights_only=False);assert ck['protocol_sha256']==sha(pp);m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);torch.set_rng_state(ck['torch_rng']);curve=ck['curve'];start=ck['updates']
   for step in range(start,256):
    m.train();opt.zero_grad();z=query_histories(m,prepared)[0];loss=F.cross_entropy(z,labels);assert torch.isfinite(loss);loss.backward();norm=torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],1.);opt.step()
    if (step+1)%64==0:
     curve.append(dict(update=step+1,loss=float(loss.detach()),gradient_norm=float(norm)));tmp=path.with_suffix('.tmp');torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),updates=step+1,curve=curve,protocol_sha256=sha(pp)),tmp);tmp.replace(path);print(seed,arm,curve[-1],flush=True)
   assert all(torch.equal(dict(m.named_parameters())[n].detach(),value) for n,value in fixed.items());final=score(m);sketches=sketch_rollouts(m,cases,v);run=dict(seed=seed,arm=arm,new_updates=256,trainable_parameters=sum(p.numel() for p in m.parameters() if p.requires_grad),initial=initial,final=final,curve=curve,sketches=sketches,checkpoint_sha256=sha(path),frozen_parameters_unchanged=True);write(result,run);runs.append(run);print('FINISHED',seed,arm,{k:v for k,v in final.items() if k!='decisions'},flush=True)
 archive=folder/'recoverable-v277.tar.gz'
 with tarfile.open(archive,'w:gz') as t:
  t.add(pp,arcname=pp.name)
  for seed,path in parents.items():t.add(path,arcname=f'parent-{seed}.pt')
  for run in runs:
   path=folder/f"{run['arm']}-{run['seed']}-256.pt";ck=torch.load(path,weights_only=False);assert ck['updates']==256 and all(int(s['step'])==256 for s in ck['optimizer']['state'].values());t.add(path,arcname=path.name)
 write(rp,dict(complete=True,protocol_sha256=sha(pp),runs=runs,archive_sha256=sha(archive),actual_new_optimizer_updates=1024,production_candidate=False,pilot_screen_passed=False,music_quality_verified=False,installed=False));print('COMPLETE DIAGNOSTIC',flush=True)
if __name__=='__main__':main()
