"""Replay frozen greedy histories and inspect probability mass; no generation/training."""
import importlib.util,json,sys,math
from pathlib import Path
from fractions import Fraction
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('e',ROOT/'scripts/evaluate-macro-native-v325.py');e=importlib.util.module_from_spec(sp);sp.loader.exec_module(e);t=e.t
from training.macro_note_model_v324 import MacroNoteModel,note_arrays,qfloat

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);r=json.loads((ROOT/'training/reports/macro-native-v325-evaluation.json').read_text());trained=json.loads((ROOT/'training/reports/macro-model-v324-training.json').read_text());cases,_=t.prior.prev.prior.cases_and_parent();cases={c['name']:c for c in cases};vocab=json.loads((ROOT/'training/research-archives/macro-notes-v323/train-vocabulary.json').read_text());dm={qfloat(x)*.75:x for x in vocab['duration_quarters']};wm={qfloat(x)*.75:x for x in vocab['wait_quarters']};records=[];loop_probs=[]
 protocol=dict(optimizer_updates=0,new_sampled_notes=0,design='Frozenv325greedyhistoriesonly;noresampling. Measurepre-predictionPdistributionandverifyrawargmax. Comparegreedyrunconfidence,notcausalattributiontosamplingPonly:greedypolicyalsochangesduration/wait.',input_sha256=t.sha(ROOT/'training/reports/macro-native-v325-evaluation.json'),implementation_sha256=t.sha(Path(__file__)),installed=False)
 pp=ROOT/'training/reports/greedy-confidence-v326-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 with torch.inference_mode():
  for run in r['results']:
   cp=next(x for x in trained['results'] if x['seed']==run['seed'])['checkpoints'][-1];model=MacroNoteModel(len(vocab['duration_quarters']),len(vocab['wait_quarters']));model.load_state_dict(load_file(cp['weights']),strict=True);model.eval()
   for row in run['greedy']:
    history=[]
    for on,off in zip(cases[row['name']]['events'][::2],cases[row['name']]['events'][1::2]):history.append(dict(pitch=on['pitch'],velocity=on['vel'],wait_quarters=str(Fraction(str(on['time']))*Fraction(4,3)) if history else '0',duration_quarters=str(Fraction(str(off['time']))*Fraction(4,3))))
    steps=[]
    for pair in row['pairs']:
     p,i,n,l=note_arrays(history);h=model.encode(p[None],i[None],n[None],torch.tensor([l]));prob=model.pitch(h).softmax(-1)[0];assert int(prob.argmax())==pair['on']['pitch'];top=prob.topk(2).values;last=history[-1]['pitch'];steps.append(dict(repeated_pitch_probability=float(prob[last]),max_probability=float(top[0]),top1_margin=float(top[0]-top[1]),entropy_nats=float(-(prob*prob.log()).sum()),greedy_repeats_last=pair['on']['pitch']==last));history.append(dict(pitch=pair['on']['pitch'],velocity=pair['on']['vel'],wait_quarters=wm[pair['on']['time']],duration_quarters=dm[pair['off']['time']]))
    pitches=[p['on']['pitch'] for p in row['pairs']];end=next((j for j in range(7,24) if len(set(pitches[j-7:j+1]))==1),None)
    if end is not None:loop_probs.extend(x['repeated_pitch_probability'] for x in steps[end-6:end+1])
    records.append(dict(seed=run['seed'],name=row['name'],has_same8=end is not None,steps=steps))
 assert len(records)==110 and len(loop_probs)>0;out=dict(complete=True,optimizer_updates=0,new_sampled_notes=0,frozen_greedy_pitch_queries=2640,same8_trajectories=sum(x['has_same8'] for x in records),first_same8_repeat_decisions=len(loop_probs),repeat_probability_mean=sum(loop_probs)/len(loop_probs),repeat_probability_min=min(loop_probs),repeat_probability_max=max(loop_probs),repeat_decisions_with_probability_below_half=sum(x<.5 for x in loop_probs),records=records,scope='Argmaxcanrepeatwithdiffuseprobabilities. Doesnotprovegoodstochasticmusicorgeneralization;allthreefieldpoliciesdiffer.',installed=False)
 (ROOT/'training/reports/greedy-confidence-v326-audit.json').write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k!='records'})
if __name__=='__main__':main()
