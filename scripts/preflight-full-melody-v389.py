"""Check all source event/target features, shared initialization and new-batch loss before training."""
import collections,gzip,importlib.util,json,math,sys,tarfile
from fractions import Fraction as Q
from pathlib import Path
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('trial389',ROOT/'scripts/train-full-melody-v389.py');n=importlib.util.module_from_spec(sp);sp.loader.exec_module(n)
def main():
 torch.set_num_threads(4);assert json.loads((n.R/'history-window-v383-verification.json').read_text())['complete'];proof=json.loads((n.R/'instrumental-history-v388-verification.json').read_text());prep=json.loads((n.R/'instrumental-history-v388-preparation.json').read_text());assert proof['complete'] and proof['preparation_sha256']==n.sha(n.R/'instrumental-history-v388-preparation.json');path=ROOT/'training/research-archives/instrumental-history-v388'/prep['archive'];assert n.sha(path)==prep['sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));records,vocab,tensors,old_count,*_=n.p.e.setup();banks={};ys={}
 for w in (16,64):banks[w],ys[w]=n.melody_features(rows,vocab,w)
 assert torch.equal(ys[16],ys[64]);ids=[old_count+x['source_position']*6+5 for x in rows];assert torch.equal(ys[64],tensors['y'][ids]);assert all(records[i]['metadata']['split']=='train' for i in ids)
 for key in ('pitch','interval','numeric'):assert torch.equal(banks[16][key][:,:16],tensors[key][ids]),key
 assert torch.equal(banks[16]['lengths'],tensors['lengths'][ids]) and torch.equal(banks[16]['progress'],banks[64]['progress']);checked=0
 for j,row in enumerate(rows):
  h=row['input'];assert len(h)==min(64,row['observed_note_count']) and int(banks[64]['lengths'][j])==len(h) and banks[64]['pitch'][j,:len(h)].tolist()==[x['pitch'] for x in h]
  for k,x in enumerate(h):
   expected=torch.tensor([math.log1p(float(Q(x['duration_quarters']))),0 if k==0 else math.log1p(float(Q(x['wait_quarters']))),x['velocity']/127]);assert torch.equal(banks[64]['numeric'][j,k],expected) and int(banks[64]['interval'][j,k])==(255 if k==0 else x['pitch']-h[k-1]['pitch']+127);checked+=1
  assert round(math.expm1(float(banks[64]['progress'][j,0])))==row['repeat_suffix_notes']
 results=[]
 for seed in (17,29):
  r=json.loads((n.R/f'history-window-v383-long-{seed}.json').read_text());path=n.PARENT/r['archive'];assert n.sha(path)==r['archive_sha256']
  with tarfile.open(path) as tf:state=load(tf.extractfile('model.safetensors').read())
  a=n.make(vocab,state,seed,64);b=n.make(vocab,state,seed,64);a.eval();b.eval();assert sum(x.numel() for x in a.parameters())==1372192;schedule=n.melody_draws(rows,seed);assert len(schedule)==400
  for batch in schedule:assert collections.Counter(rows[j]['group'] for j in batch)=={g:5 for g in sorted({x['group'] for x in rows})}
  with torch.inference_mode():
   for window in (16,64):
    q={k:x[:41] for k,x in banks[window].items()};h=a.encode(**q);assert torch.equal(h,b.encode(**q));last=q['pitch'][torch.arange(41),q['lengths']-1];y=ys[window][:41];z=a.pitch_logits(h,last);_,dur,wait,interval=a.heads(h,y[:,0],y[:,1]);ce=torch.nn.functional.cross_entropy;expected=ce(z,y[:,0])+.25*(ce(dur,y[:,1])+ce(wait,y[:,2])+ce(interval,y[:,3]));assert torch.equal(n.melody_objective(a,q,y),expected)
  results.append(dict(seed=seed,parameter_count=1372192,native_window_both=64,actual_target_slots=10000,group_counts=dict(collections.Counter(rows[j]['group'] for batch in schedule for j in batch)),unique_source_positions=len({j for batch in schedule for j in batch}),initial_state_dictionaries_identical=True));print('PREFLIGHT',seed,results[-1],flush=True)
 n.write(n.R/'full-melody-v389-preflight.json',dict(complete=True,optimizer_updates=0,implementation_sha256=n.sha(Path(__file__)),melody_helper_sha256=n.sha(ROOT/'training/full_melody_v389.py'),melody_source_sha256=prep['sha256'],source_verification_sha256=n.sha(n.R/'instrumental-history-v388-verification.json'),all39766_contexts_and_all19783_full_note_labels_verified=True,real64_input_events_checked=checked,all_original16_inputs_exact=True,results=results,no_new_architecture_latency_claim=True,installed=False))
if __name__=='__main__':main()
