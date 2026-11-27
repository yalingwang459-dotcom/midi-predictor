"""Audit archived relative-head probabilities and exact observer-state cycles, no updates."""
import gzip,hashlib,importlib.util,json,sys,tarfile
from fractions import Fraction as Q
from pathlib import Path
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('trial',ROOT/'scripts/train-added-lengths-v354.py');n=importlib.util.module_from_spec(sp);sp.loader.exec_module(n)
from training.macro_note_model_v324 import note_arrays,qfloat
R=n.R;A=ROOT/'training/research-archives/loop-state-v356';sha=n.p.sha

def state(history):
 p,i,num,l=note_arrays(history);h=hashlib.sha256()
 for x in (p,i,num,torch.tensor(l)):h.update(x.numpy().tobytes())
 return p,i,num,l,h.hexdigest()

def prefix(case):
 out=[]
 for a,b in zip(case['events'][::2],case['events'][1::2]):out.append(dict(pitch=a['pitch'],velocity=a['vel'],wait_quarters=str(Q(str(a['time']))*Q(4,3)) if out else '0',duration_quarters=str(Q(str(b['time']))*Q(4,3))))
 return out

def replay(model,case,row,vocab):
 history=prefix(case);steps=[];seen={};firstcycle=None
 with torch.inference_mode():
  for j,pair in enumerate(row['pairs']):
   p,i,num,l,digest=state(history);h=model.encode(p[None],i[None],num[None],torch.tensor([l]));logit=model.pitch_logits(h,torch.tensor([history[-1]['pitch']]));prob=logit.softmax(-1)[0];pitch=int(logit.argmax(-1));assert pitch==pair['on']['pitch'];c=h+model.next_pitch(torch.tensor([pitch]));d=int(model.duration(c.tanh()).argmax());w=int(model.wait((c+model.duration_emb(torch.tensor([d]))).tanh()).argmax());duration=vocab['duration_quarters'][d];wait=vocab['wait_quarters'][w];assert qfloat(duration)*.75==pair['off']['time'] and qfloat(wait)*.75==pair['on']['time'];top=prob.topk(5);last=history[-1]['pitch']
   if digest in seen and firstcycle is None:firstcycle=dict(start_step=seen[digest],repeat_at_step=j,period=j-seen[digest])
   seen.setdefault(digest,j);history.append(dict(pitch=pitch,velocity=history[-1]['velocity'],duration_quarters=duration,wait_quarters=wait));after=state(history)[-1]
   steps.append(dict(step=j,input_length=l,input_sha256=digest,next_input_sha256=after,exact_fixed_point=after==digest,pitch=pitch,last_pitch=last,repeat_probability=float(prob[last]),change_probability=float(1-prob[last]),top5_pitches=top.indices.tolist(),top5_probabilities=top.values.tolist(),top1_margin=float(top.values[0]-top.values[1]),entropy_nats=float(-(prob*prob.clamp_min(1e-30).log()).sum()),duration_quarters=duration,wait_quarters=wait))
 return dict(name=row['name'],suite=row['suite'],prefix_pitches=[x['pitch'] for x in prefix(case)],first_repeated_state=firstcycle,steps=steps)

def main():
 A.mkdir(exist_ok=True);torch.use_deterministic_algorithms(True);torch.set_num_threads(1);vocab=json.loads((n.e.DATA/'train-vocabulary.json').read_text());cases={x['name']:x for x in json.loads((R/'macro-native-v325-protocol.json').read_text())['cases']};index=json.loads((R/'added-lengths-v354-training.json').read_text());protocol=dict(date='2026-11-27',optimizer_updates=0,implementation_sha256=sha(Path(__file__)),input_training_sha256=sha(R/'added-lengths-v354-training.json'),case_protocol_sha256=sha(R/'macro-native-v325-protocol.json'),scope='Frozen354greedyhistories all4models/all55cases, exactrelativepitch/duration/wait replay. Inspect top5, repeatmass, observerhash cycles. Repeatedstates explain persistence under deterministic self-feedback, not why source learning chose the first wrong note or a universal sole cause. v326 already found diffuse argmax repetition in older models; this revisits current models and exact-state dynamics.',frozen_before_probability_queries=True,installed=False)
 n.e.c.t.b.t.role.freeze(R/'loop-state-v356-protocol.json',protocol);results=[]
 for item in index['results']:
  r=json.loads((R/item['report']).read_text());path=n.A/r['archive'];assert sha(path)==r['archive_sha256']
  with tarfile.open(path) as tf:model=n.t.make(vocab,load(tf.extractfile('model.safetensors').read()))
  model.eval();path=n.A/r['native']['archive'];assert sha(path)==r['native']['sha256'];rows=json.loads(gzip.decompress(path.read_bytes()))['greedy'];audits=[replay(model,cases[row['name']],row,vocab) for row in rows];assert len(audits)==55;out=A/f"{r['label']}.json.gz";out.write_bytes(gzip.compress(json.dumps(audits,separators=(',',':')).encode(),mtime=0));c4=next(x for x in audits if x['name']=='short2-input9-stream17');summary=dict(label=r['label'],archive=out.name,sha256=sha(out),queries=len(audits)*24,exact_state_cycle_cases=sum(x['first_repeated_state'] is not None for x in audits),fixed_point_cases=sum(any(s['exact_fixed_point'] for s in x['steps']) for x in audits),C4=c4);results.append(summary);print(r['label'],'C4',[(s['step'],round(s['repeat_probability'],4),s['exact_fixed_point']) for s in c4['steps'] if s['step'] in (0,1,2,7,15,23)],'cycle',c4['first_repeated_state'],flush=True)
 n.p.write(R/'loop-state-v356-audit.json',dict(complete=True,optimizer_updates=0,new_sampled_notes=0,pitch_duration_wait_queries_verified=5280,results=results,installed=False,musicality_verified=False))
if __name__=='__main__':main()
