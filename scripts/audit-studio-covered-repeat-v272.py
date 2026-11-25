"""Post-trial source-only 16-note context repetition audit; zero updates."""
import json,gzip,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.relative_midi_model import RelativeMidiModel
from training.batched_midi_queries import prepare_history,query_histories
from training.midi_observation import runtime_window_notes,midi_note_history
from training.studio_task_learning import sha

torch.set_num_threads(1);p=json.loads((ROOT/'training/reports/studio-lieder-v272-protocol.json').read_text());v=p['vocab'];cp=ROOT/'training/research-archives/studio-expanded-v268/candidate-segments.json.gz';lines=json.loads(gzip.decompress(cp.read_bytes()));prepared=[];truth=[]
for li,line in enumerate(lines):
 ps=[n['pitch'] for n in line['notes']]
 for i in range(3,len(ps)-1):
  if len(set(ps[i-3:i+1]))!=1:continue
  ns,_=runtime_window_notes(line['notes'],i,16,line['meter']);prepared.append(prepare_history(midi_note_history(ns,line['meter'])));truth.append(dict(line=li,index=i,kind='repeat_continue' if ps[i+1]==ps[i] else 'repeat_exit',target=ps[i+1]-ps[i]))
assert len(truth)==29;out=[]
for seed in p['seeds']:
 for arm in ['uniform']+p['arms']:
  path=ROOT/f'training/research-archives/studio-lieder-v269/expanded-{seed}-256.pt' if arm=='uniform' else ROOT/f'training/research-archives/studio-lieder-v272/{arm}-{seed}-256.pt';m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval()
  with torch.inference_mode():z=query_histories(m,prepared)[0];pred=z.argmax(-1)-127;probs=z.softmax(-1)[:,127]
  decisions=[dict(**t,predicted_interval=int(y),repeat_probability=float(prob)) for t,y,prob in zip(truth,pred,probs)];out.append(dict(seed=seed,arm=arm,checkpoint_sha256=sha(path),exit_exact=sum(d['kind']=='repeat_exit' and d['predicted_interval']==d['target'] for d in decisions),exit_wrongly_same=sum(d['kind']=='repeat_exit' and d['predicted_interval']==0 for d in decisions),continued_exact=sum(d['kind']=='repeat_continue' and d['predicted_interval']==0 for d in decisions),decisions=decisions))
r=dict(context_length=16,positions=29,repeat_exit=16,repeat_continue=13,runs=out,optimizer_updates=0,scope='Post-trial TRAINsource diagnostic, not independent generalization/music-quality validation. Fixed four endpoints, no model or acceptance changes.');(ROOT/'training/reports/studio-lieder-v272-repeat-audit.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps([{k:v for k,v in x.items() if k!='decisions'} for x in out],indent=2))
