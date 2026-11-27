"""Independent recomputation of frozen probability/state-cycle evidence."""
import gzip,hashlib,importlib.util,json,sys,tarfile
from fractions import Fraction
from pathlib import Path
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('audit',ROOT/'scripts/audit-loop-state-v356.py');a=importlib.util.module_from_spec(sp);sp.loader.exec_module(a)
from training.macro_note_model_v324 import note_arrays,qfloat

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);audit=json.loads((a.R/'loop-state-v356-audit.json').read_text());protocol=json.loads((a.R/'loop-state-v356-protocol.json').read_text());assert protocol['implementation_sha256']==a.sha(ROOT/'scripts/audit-loop-state-v356.py');assert protocol['input_training_sha256']==a.sha(a.R/'added-lengths-v354-training.json');cases={x['name']:x for x in json.loads((a.R/'macro-native-v325-protocol.json').read_text())['cases']};vocab=json.loads((a.n.e.DATA/'train-vocabulary.json').read_text());queries=0;fixed=cycles=0
 for result in audit['results']:
  r=json.loads((a.R/f"added-lengths-v354-{result['label']}.json").read_text());path=a.n.A/r['archive'];assert a.sha(path)==r['archive_sha256']
  with tarfile.open(path) as tf:model=a.n.t.make(vocab,load(tf.extractfile('model.safetensors').read()))
  model.eval();path=a.A/result['archive'];assert a.sha(path)==result['sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));native=json.loads(gzip.decompress((a.n.A/r['native']['archive']).read_bytes()))['greedy'];byname={x['name']:x for x in native};assert len(rows)==55
  for row in rows:
   history=[];seen={};first=None;countfixed=False
   for on,off in zip(cases[row['name']]['events'][::2],cases[row['name']]['events'][1::2]):history.append(dict(pitch=on['pitch'],velocity=on['vel'],duration_quarters=str(Fraction(str(off['time']))*Fraction(4,3)),wait_quarters='0' if not history else str(Fraction(str(on['time']))*Fraction(4,3))))
   with torch.inference_mode():
    for j,(expected,pair) in enumerate(zip(row['steps'],byname[row['name']]['pairs'])):
     pitch,interval,numeric,length=note_arrays(history);parts=(pitch,interval,numeric,torch.tensor(length));digest=hashlib.sha256(b''.join(x.numpy().tobytes() for x in parts)).hexdigest();assert digest==expected['input_sha256'] and length==expected['input_length'];h=model.encode(pitch[None],interval[None],numeric[None],torch.tensor([length]));prob=model.pitch_logits(h,torch.tensor([history[-1]['pitch']])).softmax(-1)[0];values,indices=torch.topk(prob,5);assert indices.tolist()==expected['top5_pitches'] and values.tolist()==expected['top5_probabilities'];last=history[-1]['pitch'];assert float(prob[last])==expected['repeat_probability'] and float(1-prob[last])==expected['change_probability'];p=int(prob.argmax());assert p==pair['on']['pitch']==expected['pitch'];c=h+model.next_pitch(torch.tensor([p]));d=int(model.duration(c.tanh()).argmax());w=int(model.wait((c+model.duration_emb(torch.tensor([d]))).tanh()).argmax());assert vocab['duration_quarters'][d]==expected['duration_quarters'] and vocab['wait_quarters'][w]==expected['wait_quarters']
     if digest in seen and first is None:
      priorj,priorparts=seen[digest];assert all(torch.equal(x,y) for x,y in zip(parts,priorparts));first=dict(start_step=priorj,repeat_at_step=j,period=j-priorj)
     seen.setdefault(digest,(j,parts));history.append(dict(pitch=p,velocity=history[-1]['velocity'],duration_quarters=vocab['duration_quarters'][d],wait_quarters=vocab['wait_quarters'][w]));np,ni,nn,nl=note_arrays(history);same=all(torch.equal(x,y) for x,y in zip(parts,(np,ni,nn,torch.tensor(nl))));assert same==expected['exact_fixed_point'];countfixed|=same;queries+=1
   assert first==row['first_repeated_state'];cycles+=int(first is not None);fixed+=int(countfixed)
  c4=next(x for x in rows if x['name']=='short2-input9-stream17');assert c4==result['C4'];print('VERIFIED',result['label'],flush=True)
 assert queries==5280;a.n.p.write(a.R/'loop-state-v356-verification.json',dict(complete=True,optimizer_updates=0,all_pitch_probability_and_three_head_queries_recomputed=queries,exact_cycle_cases_verified=cycles,exact_fixed_point_cases_verified=fixed,actual_tensor_equality_checked_not_only_hashes=True,installed=False))
if __name__=='__main__':main()
