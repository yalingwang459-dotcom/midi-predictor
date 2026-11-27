"""Read-only post-trial ablation: establish numerical current-head influence, not quality."""
import importlib.util,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('trial',ROOT/'scripts/train-forecast-fusion-v363.py');n=importlib.util.module_from_spec(sp);sp.loader.exec_module(n)
from training.macro_note_model_v324 import note_arrays
from training.forecast_fusion_v363 import make

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);vocab=json.loads((n.p.n.e.DATA/'train-vocabulary.json').read_text());np=json.loads((n.R/'macro-native-v325-protocol.json').read_text());names=set(np['greedy_unique_case_names']);cases=[x for x in np['cases'] if x['name'] in names];out=[]
 for seed in (17,29):
  r=json.loads((n.R/f'forecast-fusion-v363-forecast-{seed}.json').read_text());path=n.A/r['archive'];assert n.sha(path)==r['archive_sha256']
  with tarfile.open(path) as tf:model=make(vocab,load(tf.extractfile('model.safetensors').read()),seed,'forecast')
  model.eval();rows=[]
  with torch.inference_mode():
   for c in cases:
    history=[]
    for a,b in zip(c['events'][::2],c['events'][1::2]):history.append(dict(pitch=a['pitch'],velocity=a['vel'],duration_quarters=str(n.p.n.Q(str(b['time']))*n.p.n.Q(4,3)),wait_quarters='0' if not history else str(n.p.n.Q(str(a['time']))*n.p.n.Q(4,3))))
    p,i,num,l=note_arrays(history);progress=n.p.n.history_progress(history);h=model.encode_base(p[None],i[None],num[None],torch.tensor([l]),progress);last=torch.tensor([history[-1]['pitch']]);model.mode='forecast';fused=model.fuse(h,last);on=model.pitch_logits(fused,last);model.mode='zero';off=model.pitch_logits(model.fuse(h,last),last);rows.append(dict(name=c['name'],max_pitch_logit_delta=float((on-off).abs().max()),argmax_changed=bool(on.argmax()!=off.argmax())))
  assert max(x['max_pitch_logit_delta'] for x in rows)>0;out.append(dict(seed=seed,model_archive_sha256=r['archive_sha256'],queries=len(rows),max_pitch_logit_delta=max(x['max_pitch_logit_delta'] for x in rows),argmax_changed=sum(x['argmax_changed'] for x in rows),rows=rows))
 n.write(n.R/'fusion-influence-v364-audit.json',dict(complete=True,optimizer_updates=0,descriptive_post_trial=True,implementation_sha256=n.sha(Path(__file__)),results=out,scope='Same trained forecast weights;zeroonlyconnectioninput to measure itsnumericaleffect. No reranking, released decoderchange, newmusicalgold or qualityclaim. Confirms active coupling can still fail all loop tests.',installed=False))
if __name__=='__main__':main()
