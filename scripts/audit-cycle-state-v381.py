"""Read-only exact input recurrence in current greedy trajectories; no model repair."""
import gzip,hashlib,importlib.util,json,sys,tarfile,collections
from pathlib import Path
from fractions import Fraction as Q
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('trial380',ROOT/'scripts/train-context-coverage-v380.py');n=importlib.util.module_from_spec(sp);sp.loader.exec_module(n)
from training.forecast_fusion_v363 import make
from training.direct_anchor_v374 import feature_hash

def state(history):
 p,i,num,l=n.b.note_arrays(history);return dict(pitch=p[None],interval=i[None],numeric=num[None],lengths=torch.tensor([l]),progress=n.b.history_progress(history))
def main():
 torch.set_num_threads(1);proto=json.loads((n.R/'macro-native-v325-protocol.json').read_text());cases={x['name']:x for x in proto['cases']};results=[]
 for seed,arm in ((17,'control'),(17,'dense'),(29,'control'),(29,'dense')):
  report=json.loads((n.R/f'context-coverage-v380-{arm}-{seed}.json').read_text());path=n.A/report['exact64']['archive'];assert n.sha(path)==report['exact64']['sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));loops=[];selected=None
  for row in rows:
   case=cases[row['name']];history=[dict(pitch=a['pitch'],velocity=a['vel'],duration_quarters=str(Q(str(b['time']))*Q(4,3)),wait_quarters='0' if k==0 else str(Q(str(a['time']))*Q(4,3))) for k,(a,b) in enumerate(zip(case['events'][::2],case['events'][1::2]))];seen={}
   for step,pair in enumerate(row['pairs']):
    f=state(history);digest=feature_hash(f,0)
    if digest in seen:
     previous=seen[digest];assert pair==row['pairs'][previous];loops.append(dict(case=row['name'],first_step=previous,repeated_step=step,period=step-previous,observed_history_notes=len(history),visible_notes=int(f['lengths'][0]),source_hash=digest))
     if selected is None or (step-previous<=8 and selected[3]-selected[2]>8):selected=(case,row,previous,step)
     break
    seen[digest]=step;history.append(dict(pitch=pair['on']['pitch'],velocity=pair['on']['vel'],duration_quarters=str(Q(str(pair['off']['time']))*Q(4,3)),wait_quarters=str(Q(str(pair['on']['time']))*Q(4,3))))
  checked=0
  if selected:
   case,row,a,b=selected;path=n.A/report['archive'];assert n.sha(path)==report['archive_sha256']
   with tarfile.open(path) as tf:model=make(json.loads((n.p.p.n.e.DATA/'train-vocabulary.json').read_text()),load(tf.extractfile('model.safetensors').read()),seed,'forecast')
   model.eval();fs=[]
   for upto in (a,b):
    history=[dict(pitch=x['pitch'],velocity=x['vel'],duration_quarters=str(Q(str(y['time']))*Q(4,3)),wait_quarters='0' if k==0 else str(Q(str(x['time']))*Q(4,3))) for k,(x,y) in enumerate(zip(case['events'][::2],case['events'][1::2]))]
    for pair in row['pairs'][:upto]:history.append(dict(pitch=pair['on']['pitch'],velocity=pair['on']['vel'],duration_quarters=str(Q(str(pair['off']['time']))*Q(4,3)),wait_quarters=str(Q(str(pair['on']['time']))*Q(4,3))))
    fs.append(state(history))
   assert all(torch.equal(fs[0][k],fs[1][k]) for k in fs[0])
   with torch.inference_mode():
    outputs=[]
    for f in fs:
     h=model.encode(**f);last=f['pitch'][0,f['lengths'][0]-1];outputs.append(model.pitch_logits(h,last[None]));checked+=1
    assert torch.equal(outputs[0],outputs[1]);assert int(outputs[0].argmax())==row['pairs'][a]['on']['pitch']
  results.append(dict(seed=seed,arm=arm,greedy_cases=len(rows),cases_with_exact_state_recurrence=len(loops),recurrences=loops,selected_recurrent_query_logits_recomputed=checked))
 out=dict(complete=True,optimizer_updates=0,implementation_sha256=n.sha(Path(__file__)),results=results,scope='Repeated actualmodelinput inclprogress andsamegreedyoutput demonstratecurrentdeterministiccycle, notproofallAB8infinite orsolecause. No perturbation/training/inferencefix. Newtrainingmayprevententeringastatecycle;thisauditdoesnotproveacontextcoveragecure.',installed=False);n.write(n.R/'cycle-state-v381-audit.json',out);print('EXACT_STATE_RECURRENCES',[(x['seed'],x['arm'],x['cases_with_exact_state_recurrence']) for x in results])
if __name__=='__main__':main()
